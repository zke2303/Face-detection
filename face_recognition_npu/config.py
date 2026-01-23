"""
配置数据类

定义检测器、识别器、视频流等配置对象。
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class MegviiConfig:
    """旷视设备连接配置"""

    device_ip: str
    device_port: str = "80"
    username: str = "admin"
    password: str = "Admin@123"
    device_name: str = ""

    def __post_init__(self):
        if not self.device_name:
            self.device_name = f"旷视设备_{self.device_ip}"

    def to_dict(self) -> dict:
        return {
            "DEVICE_IP": self.device_ip,
            "DEVICE_PORT": self.device_port,
            "USERNAME": self.username,
            "PASSWORD": self.password,
        }


@dataclass
class YOLOConfig:
    """YOLO检测配置"""

    model_path: str = "yolov8n-face-lindevs.pt"
    device: Optional[str] = None
    conf_threshold: float = 0.7
    frontal_only: bool = True
    frontal_threshold: float = 0.5


@dataclass
class RK3588DecoderOptions:
    """RK3588 硬件解码配置"""

    backend: str = "rkmpp"  # rkmpp, ffmpeg, gstreamer, default
    codec: str = "auto"  # auto, h264, hevc
    use_hw_decoder: bool = True
    rtsp_transport: str = "tcp"
    buffer_size: int = 1024000
    low_latency: bool = True


@dataclass
class StreamConfig:
    """视频流配置"""

    stream_id: int
    source: str
    name: str = ""
    backend: Optional[str] = None
    codec: Optional[str] = None
    decoder_options: Optional[RK3588DecoderOptions] = None

    def __post_init__(self):
        if not self.name:
            self.name = f"stream_{self.stream_id}"


@dataclass
class AlarmConfig:
    """告警推送配置"""

    enabled: bool = False
    server_url: str = ""
    device_sn: str = ""
    device_id: int = 0
    device_name: str = ""
    verbose: bool = False


@dataclass
class DetectorConfig:
    """检测器总配置"""

    megvii_devices: List[MegviiConfig]
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    streams: List[StreamConfig] = field(default_factory=list)
    output_dir: str = "faces_output"
    csv_output: str = "recognition_results.csv"
    recognition_threshold: float = 0.6
    max_workers: int = 4
    alarm: Optional[AlarmConfig] = None
    # RK3588 特定配置
    target_platform: str = "rk3588"
    use_npu: bool = False
    decoder_options: RK3588DecoderOptions = field(default_factory=RK3588DecoderOptions)
