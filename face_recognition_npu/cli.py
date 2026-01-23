"""
命令行入口

提供 face-recognition 命令行工具。
"""

import argparse
import os
import time
import threading
import queue
import cv2
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable

from .config import DetectorConfig, MegviiConfig, YOLOConfig, StreamConfig, AlarmConfig
from .alarm.pusher import AlarmPusher
from .recognizers.megvii import MegviiMegcubeFaceRecognizer, FaceRecognizeResult


class MegviiDeviceManager:
    """旷视设备管理器"""

    def __init__(self, device_configs: List[MegviiConfig]):
        self.devices = {}
        self.device_configs = device_configs
        self._lock = threading.Lock()
        self._init_devices()

    def _init_devices(self):
        for config in self.device_configs:
            try:
                recognizer = MegviiMegcubeFaceRecognizer(config.to_dict())
                self.devices[config.device_name] = recognizer
                print(f"  ✓ {config.device_name} ({config.device_ip}) 连接成功")
            except Exception as e:
                print(f"  ✗ {config.device_name} ({config.device_ip}) 连接失败: {e}")

    def recognize_on_device(
        self, device_name: str, face_img, confidence_threshold: float
    ):
        recognizer = self.devices.get(device_name)
        if not recognizer:
            return device_name, None

        try:
            result = recognizer.recognize_faces(
                frame=face_img, confidence_threshold=confidence_threshold
            )
            return device_name, result
        except Exception as e:
            print(f"  ! {device_name} 识别错误: {e}")
            return device_name, None

    def logout_all(self):
        for device_name, recognizer in self.devices.items():
            try:
                recognizer.logout()
                print(f"  ✓ {device_name} 已登出")
            except Exception as e:
                print(f"  ✗ {device_name} 登出失败: {e}")

    @property
    def device_count(self) -> int:
        return len(self.devices)

    @property
    def device_names(self) -> List[str]:
        return list(self.devices.keys())


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO + Megvii Face Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 检测模式
    parser.add_argument("--npu", action="store_true", help="Use RKNN NPU acceleration")
    parser.add_argument(
        "--target",
        type=str,
        default="rk3588",
        help="NPU target platform (default: rk3588)",
    )

    # YOLO 配置
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-face.rknn",
        help="Path to model file (.pt for PyTorch, .rknn for NPU)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Computing device (e.g., 'cpu', 'cuda') for PyTorch mode",
    )
    parser.add_argument(
        "--yolo-conf-thresh",
        type=float,
        default=0.5,
        help="YOLO detection confidence threshold",
    )
    parser.add_argument(
        "--conf-thresh",
        type=float,
        default=None,
        help="(Deprecated) Alias for --yolo-conf-thresh",
    )
    parser.add_argument(
        "--frontal-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only detect frontal faces",
    )
    parser.add_argument(
        "--frontal-threshold",
        type=float,
        default=0.5,
        help="Threshold for frontal face detection",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=640,
        help="Model input size (0 for original image size)",
    )

    # 视频流配置
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source (camera index, file path, or RTSP URL)",
    )
    parser.add_argument(
        "--stream-name", type=str, default="MainStream", help="Name of the video stream"
    )
    parser.add_argument(
        "--stream-backend",
        type=str,
        default=None,
        help="Video stream backend (e.g., vaapi, cuda, dxva2)",
    )

    # 旷视设备配置
    parser.add_argument(
        "--megvii-ip",
        type=str,
        default="192.168.1.100",
        help="Megvii device IP address",
    )
    parser.add_argument(
        "--megvii-user", type=str, default="admin", help="Megvii device username"
    )
    parser.add_argument(
        "--megvii-pass", type=str, default="admin", help="Megvii device password"
    )
    parser.add_argument(
        "--megvii-port", type=str, default="80", help="Megvii device port"
    )
    parser.add_argument(
        "--megvii-conf-thresh",
        type=float,
        default=0.7,
        help="Megvii recognition confidence threshold",
    )

    # 输出配置
    parser.add_argument(
        "--output-dir",
        type=str,
        default="faces_output",
        help="Output directory for detected faces",
    )
    parser.add_argument(
        "--csv-output",
        type=str,
        default="recognition_results.csv",
        help="CSV file for recognition results",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max workers for processing",
    )

    # 告警配置
    parser.add_argument("--alarm-url", type=str, help="Alarm server URL")
    parser.add_argument(
        "--device-sn", type=str, default="UNKNOWN_SN", help="Device SN for alarm"
    )
    parser.add_argument("--device-id", type=int, default=1, help="Device ID for alarm")
    parser.add_argument(
        "--device-name",
        type=str,
        default="FaceRecognition_Device",
        help="Device name for alarm",
    )
    parser.add_argument(
        "--alarm-verbose", action="store_true", help="Enable verbose alarm logging"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # 强制使用 TCP 传输以减少丢包导致的解码错误 (H.265敏感)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

    print("===== Face Recognition System =====")
    print(f"Mode: {'NPU (RKNN)' if args.npu else 'PyTorch'}")
    print(f"Model: {args.model}")
    print(f"Source: {args.source}")
    print(f"Megvii IP: {args.megvii_ip}")

    # 处理 source
    source = args.source
    if source.isdigit():
        source = int(source)

    # 处理 thresholds
    yolo_thresh = args.yolo_conf_thresh
    if args.conf_thresh is not None:
        yolo_thresh = args.conf_thresh
        print(
            f"警告: --conf-thresh 已弃用，请使用 --yolo-conf-thresh。当前使用值: {yolo_thresh}"
        )

    # 构建配置
    megvii_config = MegviiConfig(
        device_ip=args.megvii_ip,
        device_port=args.megvii_port,
        username=args.megvii_user,
        password=args.megvii_pass,
        device_name=f"Megvii_{args.megvii_ip}",
    )

    yolo_config = YOLOConfig(
        model_path=args.model,
        device=args.device,
        conf_threshold=yolo_thresh,
        frontal_only=args.frontal_only,
        frontal_threshold=args.frontal_threshold,
    )

    stream_config = StreamConfig(
        stream_id=1,
        source=source,
        name=args.stream_name,
        backend=args.stream_backend,
    )

    # 默认后端处理: 如果用户未指定且在NPU模式下，默认使用 FFmpeg RKMPP
    if args.npu and stream_config.backend is None:
        stream_config.backend = "ffmpeg"
        print("NPU 模式下自动启用 FFmpeg 硬件解码后端 (RKMPP)")

    alarm_config = None
    if args.alarm_url:
        alarm_config = AlarmConfig(
            enabled=True,
            server_url=args.alarm_url,
            device_sn=args.device_sn,
            device_id=args.device_id,
            device_name=args.device_name,
        )

    config = DetectorConfig(
        megvii_devices=[megvii_config],
        yolo=yolo_config,
        streams=[stream_config],
        output_dir=args.output_dir,
        csv_output=args.csv_output,
        alarm=alarm_config,
        recognition_threshold=args.megvii_conf_thresh,
        max_workers=args.max_workers,
    )

    # 根据模式选择检测器
    if args.npu:
        from .detectors.rknn_detector import MultiStreamFaceDetectorRKNN

        print("\n正在初始化 RKNN 检测器...")
        # 这里需要一个集成类，暂时只初始化检测器
        detector = MultiStreamFaceDetectorRKNN(
            output_dir=config.output_dir,
            model_path=config.yolo.model_path,
            conf_threshold=config.yolo.conf_threshold,
            frontal_only=config.yolo.frontal_only,
            frontal_threshold=config.yolo.frontal_threshold,
            target_platform=args.target,
            input_size=args.input_size,
        )
    else:
        from .detectors.yolo_detector import MultiStreamFaceDetectorYOLO

        print("\n正在初始化 YOLO 检测器...")
        detector = MultiStreamFaceDetectorYOLO(
            output_dir=config.output_dir,
            model_path=config.yolo.model_path,
            device=config.yolo.device,
            conf_threshold=config.yolo.conf_threshold,
            frontal_only=config.yolo.frontal_only,
            frontal_threshold=config.yolo.frontal_threshold,
        )

    # 初始化旷视设备
    print("\n正在连接旷视设备...")
    device_manager = MegviiDeviceManager(config.megvii_devices)

    if device_manager.device_count == 0:
        print("没有可用的旷视设备，将继续运行但不进行识别")
    else:
        print(f"旷视识别置信度阈值: {args.megvii_conf_thresh * 100:.0f}%")

    # 初始化告警推送
    alarm_pusher = None
    if alarm_config and alarm_config.enabled:
        alarm_pusher = AlarmPusher(
            server_url=alarm_config.server_url,
            device_sn=alarm_config.device_sn,
            device_id=alarm_config.device_id,
            device_name=alarm_config.device_name,
            verbose=args.alarm_verbose,
        )
        print(f"告警推送已启用: {alarm_config.server_url}")

    # 添加视频流
    detector.add_stream(
        stream_id=stream_config.stream_id,
        source=stream_config.source,
        stream_name=stream_config.name,
        backend=stream_config.backend,
    )

    print("\n开始检测（按 Ctrl+C 停止）...\n")

    # 识别统计
    recognize_count = 0
    recognize_success = 0
    recognition_records = []  # 收集识别成功的记录

    def on_face_detected(face_info: dict):
        """人脸检测回调：执行识别"""
        nonlocal recognize_count, recognize_success
        recognize_count += 1

        filepath = face_info["filepath"]
        background_path = face_info.get("background_path")
        stream_name = face_info["stream_name"]
        timestamp = face_info["timestamp"]

        # 读取人脸图像
        face_img = cv2.imread(filepath)
        if face_img is None:
            print(f"  [!] 无法读取人脸图像: {filepath}")
            return

        # 在所有设备上尝试识别
        for device_name in device_manager.device_names:
            start_time = time.time()
            # 使用 0 阈值以获取最佳匹配结果，无论置信度如何
            device_name, result = device_manager.recognize_on_device(
                device_name, face_img, 0.0
            )
            elapsed_ms = int((time.time() - start_time) * 1000)

            if result:
                confidence_pct = result.score * 100
                is_match = result.score >= args.megvii_conf_thresh

                if is_match:
                    recognize_success += 1
                    print(
                        f"  ✓ [识别成功] "
                        f"face_id: {result.person_id}, "
                        f"姓名: {result.person_name}, "
                        f"置信度: {confidence_pct:.1f}%, "
                        f"分组: {result.group_name} ({result.group_id}), "
                        f"用时: {elapsed_ms}ms, "
                        f"来源: {stream_name}"
                    )

                    # 收集识别记录
                    recognition_records.append(
                        {
                            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                            "face_id": result.person_id,
                            "person_name": result.person_name,
                            "confidence": confidence_pct,
                            "group_name": result.group_name,
                            "group_id": result.group_id,
                            "time_ms": elapsed_ms,
                            "stream_name": stream_name,
                            "face_image": filepath,
                            "background_image": background_path,
                        }
                    )

                    # 推送告警
                    if alarm_pusher:
                        alarm_pusher.push_alarm(
                            person_uuid=result.person_id,
                            person_name=result.person_name,
                            face_score=result.score,
                            face_image_path=filepath,
                            background_image_path=background_path,
                        )
                else:
                    # 识别到了人，但置信度不足
                    print(
                        f"  - [未识别] "
                        f"最佳匹配: {result.person_name} ({confidence_pct:.1f}%), "
                        f"来源: {stream_name}, "
                        f"用时: {elapsed_ms}ms"
                    )
            else:
                # 连最相似的人都没找到（通常是图片质量问题或没有人脸）
                print(
                    f"  - [未识别] 无匹配人脸, 来源: {stream_name}, 用时: {elapsed_ms}ms"
                )

    try:
        detector.start_detection_with_callback(on_face_detected)
    except KeyboardInterrupt:
        print("\n接收到中断信号，正在停止...")
    finally:
        detector.stop_detection()
        device_manager.logout_all()

        # 使用 pandas 统计
        print("\n" + "=" * 50)
        print("统计信息:")
        print("=" * 50)
        stats = detector.get_statistics()
        print(f"  总计检测人脸: {stats.get('total_faces', 0)}")
        print(f"  过滤侧脸: {stats.get('total_filtered', 0)}")
        print(f"  识别请求: {recognize_count}")
        print(f"  识别成功: {recognize_success}")

        if recognition_records:
            df = pd.DataFrame(recognition_records)

            # 按人员统计
            print("\n" + "-" * 50)
            print("识别人员统计:")
            print("-" * 50)
            person_stats = (
                df.groupby(["face_id", "person_name"])
                .agg({"confidence": ["count", "mean", "min", "max"], "time_ms": "mean"})
                .round(1)
            )
            person_stats.columns = [
                "识别次数",
                "平均置信度%",
                "最低置信度%",
                "最高置信度%",
                "平均耗时ms",
            ]
            person_stats = person_stats.reset_index()
            person_stats.columns = [
                "face_id",
                "姓名",
                "识别次数",
                "平均置信度%",
                "最低置信度%",
                "最高置信度%",
                "平均耗时ms",
            ]
            print(person_stats.to_string(index=False))

            # 保存到 CSV
            csv_path = config.csv_output
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"\n识别记录已保存到: {csv_path}")


if __name__ == "__main__":
    main()
