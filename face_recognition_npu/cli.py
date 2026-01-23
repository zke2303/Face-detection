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
        description="YOLO + Megvii Face Recognition System (RK3588 NPU Accelerated)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # PyTorch 模式 (开发环境)
  python -m face_recognition_npu.cli --source 0 --megvii-ip 192.168.1.100

  # RK3588 NPU 模式 (自动使用 RKMPP 硬件解码)
  python -m face_recognition_npu.cli --npu --source rtsp://192.168.1.64/stream1

  # 指定编码格式
  python -m face_recognition_npu.cli --npu --source rtsp://... --decoder-codec hevc
        """,
    )

    # 检测模式
    mode_group = parser.add_argument_group("运行模式")
    mode_group.add_argument(
        "--npu",
        action="store_true",
        help="使用 RK3588 NPU 加速 (自动启用 RKMPP 硬件解码)",
    )
    mode_group.add_argument(
        "--async",
        dest="async_mode",
        action="store_true",
        help="使用异步多线程模式 (解耦视频解码和人脸识别)",
    )
    mode_group.add_argument(
        "--target",
        type=str,
        default="rk3588",
        choices=["rk3588", "rk3568", "rk3566"],
        help="NPU 目标平台 (默认: rk3588)",
    )

    # YOLO 配置
    yolo_group = parser.add_argument_group("YOLO 检测配置")
    yolo_group.add_argument(
        "--model",
        type=str,
        default="yolov8n-face.rknn",
        help="模型文件路径 (.pt 用于 PyTorch, .rknn 用于 NPU)",
    )
    yolo_group.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch 计算设备 (cpu, cuda)",
    )
    yolo_group.add_argument(
        "--yolo-conf-thresh",
        type=float,
        default=0.5,
        help="YOLO 检测置信度阈值 (默认: 0.5)",
    )
    yolo_group.add_argument(
        "--conf-thresh",
        type=float,
        default=None,
        help="(已弃用) 请使用 --yolo-conf-thresh",
    )
    yolo_group.add_argument(
        "--frontal-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="只检测正脸 (默认: 启用)",
    )
    yolo_group.add_argument(
        "--frontal-threshold",
        type=float,
        default=0.5,
        help="正脸判断阈值 (默认: 0.5)",
    )
    yolo_group.add_argument(
        "--input-size",
        type=int,
        default=640,
        help="模型输入尺寸 (0 表示使用原图尺寸, 默认: 640)",
    )

    # 视频流配置
    stream_group = parser.add_argument_group("视频流配置")
    stream_group.add_argument(
        "--source",
        type=str,
        default="0",
        help="视频源 (摄像头索引、文件路径或 RTSP URL)",
    )
    stream_group.add_argument(
        "--stream-name", type=str, default="MainStream", help="视频流名称"
    )

    # RK3588 硬件解码配置
    decoder_group = parser.add_argument_group("RK3588 硬件解码配置")
    decoder_group.add_argument(
        "--decoder-backend",
        type=str,
        default="rkmpp",
        choices=["rkmpp", "ffmpeg", "gstreamer", "default"],
        help="解码后端 (rkmpp, ffmpeg, gstreamer, default)",
    )
    decoder_group.add_argument(
        "--decoder-codec",
        type=str,
        default="auto",
        choices=["auto", "h264", "hevc", "h265"],
        help="视频编码格式 (auto, h264, hevc)",
    )
    decoder_group.add_argument(
        "--force-h264",
        action="store_true",
        help="强制使用 H.264 解码 (解决 H.265 兼容性问题)",
    )
    decoder_group.add_argument(
        "--no-hw-decoder",
        action="store_true",
        help="禁用硬件解码 (使用软件解码)",
    )
    decoder_group.add_argument(
        "--rtsp-transport",
        type=str,
        default="tcp",
        choices=["tcp", "udp"],
        help="RTSP 传输协议 (tcp, udp)",
    )


    # 旷视设备配置
    megvii_group = parser.add_argument_group("旷视设备配置")
    megvii_group.add_argument(
        "--megvii-ip",
        type=str,
        default="192.168.1.100",
        help="旷视设备 IP 地址",
    )
    megvii_group.add_argument(
        "--megvii-user", type=str, default="admin", help="旷视设备用户名"
    )
    megvii_group.add_argument(
        "--megvii-pass", type=str, default="admin", help="旷视设备密码"
    )
    megvii_group.add_argument(
        "--megvii-port", type=str, default="80", help="旷视设备端口"
    )
    megvii_group.add_argument(
        "--megvii-conf-thresh",
        type=float,
        default=0.7,
        help="旷视识别置信度阈值 (默认: 0.7)",
    )

    # 输出配置
    output_group = parser.add_argument_group("输出配置")
    output_group.add_argument(
        "--output-dir",
        type=str,
        default="faces_output",
        help="人脸图片输出目录",
    )
    output_group.add_argument(
        "--csv-output",
        type=str,
        default="recognition_results.csv",
        help="识别结果 CSV 文件",
    )
    output_group.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="最大工作线程数",
    )
    output_group.add_argument(
        "--queue-size",
        type=int,
        default=10,
        help="异步模式队列大小 (默认: 10)",
    )

    # 告警配置
    alarm_group = parser.add_argument_group("告警推送配置")
    alarm_group.add_argument("--alarm-url", type=str, help="告警服务器 URL")
    alarm_group.add_argument(
        "--device-sn", type=str, default="UNKNOWN_SN", help="设备序列号"
    )
    alarm_group.add_argument("--device-id", type=int, default=1, help="设备 ID")
    alarm_group.add_argument(
        "--device-name",
        type=str,
        default="FaceRecognition_Device",
        help="设备名称",
    )
    alarm_group.add_argument(
        "--alarm-verbose", action="store_true", help="详细告警日志"
    )

    return parser.parse_args()


def run_async_mode(args) -> None:
    """
    异步多线程模式入口
    
    使用生产者-消费者模式，主线程负责视频解码和YOLO检测，
    识别线程负责调用旷视API进行人脸识别。
    """
    import numpy as np
    from .async_pipeline import AsyncFaceRecognitionPipeline

    print("\n" + "=" * 60)
    print("  Face Recognition System (异步多线程模式)")
    print("=" * 60)
    print(f"模型文件: {args.model}")
    print(f"视频源: {args.source}")
    print(f"队列大小: {args.queue_size}")
    print(f"识别线程数: {args.max_workers}")
    print(f"旷视设备: {args.megvii_ip}")
    print("=" * 60)

    # 处理 source
    source = args.source
    if source.isdigit():
        source = int(source)

    # 处理 thresholds
    yolo_thresh = args.yolo_conf_thresh
    if args.conf_thresh is not None:
        yolo_thresh = args.conf_thresh
        print(f"警告: --conf-thresh 已弃用，请使用 --yolo-conf-thresh。当前使用值: {yolo_thresh}")

    # 初始化旷视设备管理器
    megvii_config = MegviiConfig(
        device_ip=args.megvii_ip,
        device_port=args.megvii_port,
        username=args.megvii_user,
        password=args.megvii_pass,
        device_name=f"Megvii_{args.megvii_ip}",
    )
    
    print("\n正在连接旷视设备...")
    device_manager = MegviiDeviceManager([megvii_config])

    if device_manager.device_count == 0:
        print("! 没有可用的旷视设备，将继续运行但不进行识别")
    else:
        print(f"✓ 旷视识别置信度阈值: {args.megvii_conf_thresh * 100:.0f}%")

    # 初始化告警推送
    alarm_pusher = None
    if args.alarm_url:
        alarm_pusher = AlarmPusher(
            server_url=args.alarm_url,
            device_sn=args.device_sn,
            device_id=args.device_id,
            device_name=args.device_name,
            verbose=args.alarm_verbose,
        )
        print(f"✓ 告警推送已启用: {args.alarm_url}")

    # 识别统计
    recognition_records = []
    recognition_lock = threading.Lock()

    def async_recognize_func(face_img: np.ndarray) -> dict:
        """异步识别回调函数"""
        if device_manager.device_count == 0:
            return {"status": "no_device"}

        result_dict = {"status": "no_match"}
        
        for device_name in device_manager.device_names:
            start_time = time.time()
            device_name, result = device_manager.recognize_on_device(
                device_name, face_img, 0.0
            )
            elapsed_ms = int((time.time() - start_time) * 1000)

            if result:
                confidence_pct = result.score * 100
                is_match = result.score >= args.megvii_conf_thresh

                result_dict = {
                    "status": "match" if is_match else "low_confidence",
                    "person_id": result.person_id,
                    "person_name": result.person_name,
                    "confidence": confidence_pct,
                    "group_name": result.group_name,
                    "time_ms": elapsed_ms,
                }

                if is_match:
                    # 收集识别记录
                    with recognition_lock:
                        recognition_records.append({
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "face_id": result.person_id,
                            "person_name": result.person_name,
                            "confidence": confidence_pct,
                            "group_name": result.group_name,
                            "group_id": result.group_id,
                            "time_ms": elapsed_ms,
                        })

                    # 推送告警
                    if alarm_pusher:
                        alarm_pusher.push_alarm(
                            person_uuid=result.person_id,
                            person_name=result.person_name,
                            face_score=result.score,
                            face_image_path=None,  # 异步模式不保存图片
                            background_image_path=None,
                        )

        return result_dict

    # 创建并运行异步管道
    pipeline = AsyncFaceRecognitionPipeline(
        video_source=source,
        model_path=args.model,
        queue_size=args.queue_size,
        yolo_conf_threshold=yolo_thresh,
        recognize_func=async_recognize_func,
        num_recognition_workers=args.max_workers,
        use_hw_decoder=not args.no_hw_decoder if hasattr(args, 'no_hw_decoder') else True,
        decoder_codec=args.decoder_codec if hasattr(args, 'decoder_codec') else "auto",
        output_dir=args.output_dir,
    )

    try:
        pipeline.run()
    finally:
        device_manager.logout_all()

        # 使用 pandas 统计
        if recognition_records:
            df = pd.DataFrame(recognition_records)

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
            csv_path = args.csv_output
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"\n识别记录已保存到: {csv_path}")


def main():
    args = parse_args()

    # 设置 RTSP 传输协议
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"rtsp_transport;{args.rtsp_transport}"
    )

    # 异步多线程模式
    if args.async_mode:
        run_async_mode(args)
        return

    print("\n" + "=" * 60)
    print("  Face Recognition System (RK3588 NPU Accelerated)")
    print("=" * 60)
    print(f"运行模式: {'NPU (RKNN + RKMPP)' if args.npu else 'PyTorch'}")
    print(f"模型文件: {args.model}")
    print(f"视频源: {args.source}")
    if args.npu:
        print(f"目标平台: {args.target}")
        print(f"解码后端: {args.decoder_backend}")
        print(f"编码格式: {args.decoder_codec}")
        print(f"硬件解码: {'禁用' if args.no_hw_decoder else '启用'}")
    print(f"旷视设备: {args.megvii_ip}")
    print("=" * 60)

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

    # 确定解码后端和编码格式
    decoder_backend = args.decoder_backend
    decoder_codec = args.decoder_codec

    if args.npu and decoder_backend == "rkmpp":
        # NPU 模式使用 RKMPP
        decoder_backend = "rkmpp"
    elif args.no_hw_decoder:
        decoder_backend = "default"

    # 强制 H.264 参数优先级最高
    if args.force_h264:
        decoder_codec = "h264"
        print("强制使用 H.264 解码模式 (解决 H.265 兼容性问题)")

    stream_config = StreamConfig(
        stream_id=1,
        source=str(source) if isinstance(source, int) else source,
        name=args.stream_name,
        backend=decoder_backend,
    )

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

        print("\n正在初始化 RKNN NPU 检测器...")
        detector = MultiStreamFaceDetectorRKNN(
            output_dir=config.output_dir,
            model_path=config.yolo.model_path,
            conf_threshold=config.yolo.conf_threshold,
            frontal_only=config.yolo.frontal_only,
            frontal_threshold=config.yolo.frontal_threshold,
            target_platform=args.target,
            input_size=args.input_size,
            use_hw_decoder=not args.no_hw_decoder,
            decoder_codec=args.decoder_codec,
        )
    else:
        from .detectors.yolo_detector import MultiStreamFaceDetectorYOLO

        print("\n正在初始化 YOLO PyTorch 检测器...")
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
        print("! 没有可用的旷视设备，将继续运行但不进行识别")
    else:
        print(f"✓ 旷视识别置信度阈值: {args.megvii_conf_thresh * 100:.0f}%")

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
        print(f"✓ 告警推送已启用: {alarm_config.server_url}")

    # 添加视频流
    print("\n正在添加视频流...")
    if args.npu:
        # NPU 模式使用新的参数
        detector.add_stream(
            stream_id=stream_config.stream_id,
            source=source,
            stream_name=stream_config.name,
            backend=decoder_backend,
            codec=decoder_codec,
        )
    else:
        detector.add_stream(
            stream_id=stream_config.stream_id,
            source=source,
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
