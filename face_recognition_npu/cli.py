"""
命令行入口

提供 face-recognition 命令行工具。
"""

import argparse
import os
import time
import threading
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any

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
    
    def recognize_on_device(self, device_name: str, face_img, confidence_threshold: float):
        recognizer = self.devices.get(device_name)
        if not recognizer:
            return device_name, None
        
        try:
            result = recognizer.recognize_faces(
                frame=face_img,
                confidence_threshold=confidence_threshold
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
        description='YOLO + Megvii Face Recognition System',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 检测模式
    parser.add_argument('--npu', action='store_true', help='Use RKNN NPU acceleration')
    parser.add_argument('--target', type=str, default='rk3588', help='NPU target platform (default: rk3588)')
    
    # YOLO 配置
    parser.add_argument('--model', type=str, default='yolov8n-face.rknn', 
                        help='Path to model file (.pt for PyTorch, .rknn for NPU)')
    parser.add_argument('--conf-thresh', type=float, default=0.5, 
                        help='Detection confidence threshold')
    
    # 视频流配置
    parser.add_argument('--source', type=str, default='0', 
                        help='Video source (camera index, file path, or RTSP URL)')
    parser.add_argument('--stream-name', type=str, default='MainStream', 
                        help='Name of the video stream')
    
    # 旷视设备配置
    parser.add_argument('--megvii-ip', type=str, required=True, 
                        help='Megvii device IP address')
    parser.add_argument('--megvii-user', type=str, default='admin', 
                        help='Megvii device username')
    parser.add_argument('--megvii-pass', type=str, required=True, 
                        help='Megvii device password')
    parser.add_argument('--megvii-port', type=str, default='80', 
                        help='Megvii device port')
    
    # 输出配置
    parser.add_argument('--output-dir', type=str, default='faces_output', 
                        help='Output directory for detected faces')
    parser.add_argument('--csv-output', type=str, default='recognition_results.csv', 
                        help='CSV file for recognition results')
    
    # 告警配置
    parser.add_argument('--alarm-url', type=str, help='Alarm server URL')
    parser.add_argument('--device-sn', type=str, help='Device SN for alarm')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("===== Face Recognition System =====")
    print(f"Mode: {'NPU (RKNN)' if args.npu else 'PyTorch'}")
    print(f"Model: {args.model}")
    print(f"Source: {args.source}")
    print(f"Megvii IP: {args.megvii_ip}")
    
    # 处理 source
    source = args.source
    if source.isdigit():
        source = int(source)
    
    # 构建配置
    megvii_config = MegviiConfig(
        device_ip=args.megvii_ip,
        device_port=args.megvii_port,
        username=args.megvii_user,
        password=args.megvii_pass,
        device_name=f"Megvii_{args.megvii_ip}"
    )
    
    yolo_config = YOLOConfig(
        model_path=args.model,
        conf_threshold=args.conf_thresh,
        frontal_only=True
    )
    
    stream_config = StreamConfig(
        stream_id=1,
        source=source,
        name=args.stream_name
    )
    
    alarm_config = None
    if args.alarm_url:
        alarm_config = AlarmConfig(
            enabled=True,
            server_url=args.alarm_url,
            device_sn=args.device_sn or "UNKNOWN_SN",
            device_id=1,
            device_name="FaceRecognition_Device"
        )
    
    config = DetectorConfig(
        megvii_devices=[megvii_config],
        yolo=yolo_config,
        streams=[stream_config],
        output_dir=args.output_dir,
        csv_output=args.csv_output,
        alarm=alarm_config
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
            target_platform=args.target
        )
    else:
        from .detectors.yolo_detector import MultiStreamFaceDetectorYOLO
        print("\n正在初始化 YOLO 检测器...")
        detector = MultiStreamFaceDetectorYOLO(
            output_dir=config.output_dir,
            model_path=config.yolo.model_path,
            conf_threshold=config.yolo.conf_threshold
        )
    
    # 初始化旷视设备
    print("\n正在连接旷视设备...")
    device_manager = MegviiDeviceManager(config.megvii_devices)
    
    if device_manager.device_count == 0:
        print("没有可用的旷视设备，将继续运行但不进行识别")
    
    # 添加视频流
    detector.add_stream(
        stream_id=stream_config.stream_id,
        source=stream_config.source,
        stream_name=stream_config.name
    )
    
    print("\n开始检测（按 Ctrl+C 停止）...\n")
    
    try:
        detector.start_detection()
    except KeyboardInterrupt:
        print("\n接收到中断信号，正在停止...")
    finally:
        detector.stop_detection()
        device_manager.logout_all()
        print("\n统计信息:")
        stats = detector.get_statistics()
        print(f"  总计保存人脸: {stats.get('total_faces', 0)}")
        print(f"  过滤侧脸: {stats.get('total_filtered', 0)}")


if __name__ == "__main__":
    main()
