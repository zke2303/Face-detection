"""
RK3588 FFmpeg 硬件解码工具模块

提供 RK3588 平台的 RKMPP 硬件解码支持，包括自动检测、配置和回退机制。
"""

import os
import subprocess
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import cv2


class VideoCodec(Enum):
    """视频编码格式"""

    H264 = "h264"
    H265 = "hevc"
    VP9 = "vp9"
    AUTO = "auto"


class DecoderBackend(Enum):
    """解码后端类型"""

    RKMPP = "rkmpp"  # RK3588 MPP 硬件解码
    FFMPEG = "ffmpeg"  # FFmpeg 软解或硬解
    GSTREAMER = "gstreamer"  # GStreamer 管道
    DEFAULT = "default"  # OpenCV 默认


@dataclass
class RK3588DecoderConfig:
    """RK3588 解码器配置"""

    backend: DecoderBackend = DecoderBackend.RKMPP
    codec: VideoCodec = VideoCodec.AUTO
    rtsp_transport: str = "tcp"
    buffer_size: int = 1024000
    timeout: int = 5000000  # 微秒
    low_latency: bool = True
    drop_frame_on_delay: bool = True


def check_rkmpp_available() -> bool:
    """
    检查 RKMPP 硬件解码是否可用

    Returns:
        bool: RKMPP 是否可用
    """
    # 检查 MPP 设备节点
    mpp_devices = ["/dev/mpp_service", "/dev/rga"]
    for dev in mpp_devices:
        if os.path.exists(dev):
            return True

    # 检查 FFmpeg 是否支持 rkmpp
    try:
        result = subprocess.run(
            ["ffmpeg", "-decoders"], capture_output=True, text=True, timeout=5
        )
        if "rkmpp" in result.stdout.lower():
            return True
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    return False


def check_ffmpeg_rkmpp_codecs() -> dict:
    """
    检查 FFmpeg 支持的 RKMPP 编解码器

    Returns:
        dict: 支持的编解码器列表
    """
    codecs = {
        "h264_rkmpp": False,
        "hevc_rkmpp": False,
        "vp9_rkmpp": False,
        "h264_rkmpp_encoder": False,
        "hevc_rkmpp_encoder": False,
    }

    try:
        # 检查解码器
        result = subprocess.run(
            ["ffmpeg", "-decoders"], capture_output=True, text=True, timeout=5
        )
        for codec in ["h264_rkmpp", "hevc_rkmpp", "vp9_rkmpp"]:
            if codec in result.stdout:
                codecs[codec] = True

        # 检查编码器
        result = subprocess.run(
            ["ffmpeg", "-encoders"], capture_output=True, text=True, timeout=5
        )
        for codec in ["h264_rkmpp", "hevc_rkmpp"]:
            if codec in result.stdout:
                codecs[f"{codec}_encoder"] = True

    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    return codecs


def probe_stream_codec(source: str) -> Optional[VideoCodec]:
    """
    探测视频流的编码格式

    Args:
        source: 视频源 (文件路径或 RTSP URL)

    Returns:
        VideoCodec: 检测到的编码格式，失败返回 None
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                source,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        codec_name = result.stdout.strip().lower()

        if codec_name in ["h264", "avc"]:
            return VideoCodec.H264
        elif codec_name in ["hevc", "h265"]:
            return VideoCodec.H265
        elif codec_name == "vp9":
            return VideoCodec.VP9

    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    return None


def build_ffmpeg_options(
    config: RK3588DecoderConfig,
    source: str,
    detected_codec: Optional[VideoCodec] = None,
) -> str:
    """
    构建 FFmpeg 捕获选项字符串

    Args:
        config: 解码器配置
        source: 视频源
        detected_codec: 已检测的编码格式

    Returns:
        str: OPENCV_FFMPEG_CAPTURE_OPTIONS 环境变量值
    """
    options = []

    # RTSP 传输协议
    if source.startswith("rtsp://"):
        options.append(f"rtsp_transport;{config.rtsp_transport}")
        options.append(f"stimeout;{config.timeout}")
        options.append(f"buffer_size;{config.buffer_size}")

    # 确定使用的编码格式
    codec = detected_codec if detected_codec else config.codec
    if codec == VideoCodec.AUTO:
        # 自动模式：优先尝试 H.265，因为监控摄像头常用
        codec = VideoCodec.H265

    # 设置硬件解码器
    if config.backend == DecoderBackend.RKMPP:
        if codec == VideoCodec.H265:
            options.append("video_codec;hevc_rkmpp")
        elif codec == VideoCodec.H264:
            options.append("video_codec;h264_rkmpp")
        elif codec == VideoCodec.VP9:
            options.append("video_codec;vp9_rkmpp")

    # 低延迟选项
    if config.low_latency:
        options.append("fflags;nobuffer")
        options.append("flags;low_delay")

    return "|".join(options)


def build_gstreamer_pipeline(
    source: str, codec: VideoCodec = VideoCodec.AUTO, width: int = 0, height: int = 0
) -> str:
    """
    构建 GStreamer 硬件解码管道

    Args:
        source: RTSP 源地址
        codec: 视频编码格式
        width: 输出宽度 (0 表示保持原始)
        height: 输出高度 (0 表示保持原始)

    Returns:
        str: GStreamer 管道字符串
    """
    if codec == VideoCodec.H265 or codec == VideoCodec.AUTO:
        depay = "rtph265depay"
        parse = "h265parse"
    elif codec == VideoCodec.H264:
        depay = "rtph264depay"
        parse = "h264parse"
    else:
        depay = "rtph264depay"
        parse = "h264parse"

    # 基础管道
    pipeline = (
        f"rtspsrc location={source} latency=100 ! {depay} ! {parse} ! mppvideodec ! "
    )

    # 可选的缩放
    if width > 0 and height > 0:
        pipeline += f"videoscale ! video/x-raw,width={width},height={height} ! "

    pipeline += "videoconvert ! appsink sync=false"

    return pipeline


class RK3588VideoCapture:
    """
    RK3588 优化的视频捕获类

    支持 RKMPP 硬件解码，自动检测编码格式，提供回退机制。
    """

    def __init__(
        self,
        source,
        config: Optional[RK3588DecoderConfig] = None,
        auto_detect_codec: bool = True,
    ):
        """
        初始化视频捕获

        Args:
            source: 视频源 (摄像头索引、文件路径或 RTSP URL)
            config: 解码器配置，None 使用默认配置
            auto_detect_codec: 是否自动检测编码格式
        """
        self.source = source
        self.config = config or RK3588DecoderConfig()
        self.cap: Optional[cv2.VideoCapture] = None
        self.detected_codec: Optional[VideoCodec] = None
        self.using_hardware: bool = False
        self.backend_name: str = "unknown"

        # 自动检测编码格式
        if auto_detect_codec and isinstance(source, str):
            self.detected_codec = probe_stream_codec(source)
            if self.detected_codec:
                print(f"检测到视频编码: {self.detected_codec.value}")

        self._open()

    def _try_rkmpp_ffmpeg(self) -> bool:
        """尝试使用 RKMPP + FFmpeg 打开视频流"""
        if not isinstance(self.source, str):
            return False

        # 构建 FFmpeg 选项
        options = build_ffmpeg_options(self.config, self.source, self.detected_codec)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
        print(f"FFmpeg 选项: {options}")

        # 尝试打开
        self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if self.cap.isOpened():
            # 尝试读取一帧验证解码器是否工作
            ret, _ = self.cap.read()
            if ret:
                self.using_hardware = True
                self.backend_name = "FFmpeg RKMPP"
                return True
            self.cap.release()

        # 如果 H.265 失败，尝试 H.264
        if self.detected_codec != VideoCodec.H264:
            print("HEVC 解码失败，尝试 H.264...")
            self.detected_codec = VideoCodec.H264
            options = build_ffmpeg_options(
                self.config, self.source, self.detected_codec
            )
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options

            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            if self.cap.isOpened():
                ret, _ = self.cap.read()
                if ret:
                    self.using_hardware = True
                    self.backend_name = "FFmpeg RKMPP (H.264)"
                    return True
                self.cap.release()

        return False

    def _try_gstreamer(self) -> bool:
        """尝试使用 GStreamer 管道打开视频流"""
        if not isinstance(self.source, str) or not self.source.startswith("rtsp://"):
            return False

        codec = self.detected_codec or VideoCodec.AUTO
        pipeline = build_gstreamer_pipeline(self.source, codec)
        print(f"GStreamer 管道: {pipeline}")

        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if self.cap.isOpened():
            ret, _ = self.cap.read()
            if ret:
                self.using_hardware = True
                self.backend_name = "GStreamer RKMPP"
                return True
            self.cap.release()

        # 尝试 H.264
        if codec != VideoCodec.H264:
            pipeline = build_gstreamer_pipeline(self.source, VideoCodec.H264)
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if self.cap.isOpened():
                ret, _ = self.cap.read()
                if ret:
                    self.using_hardware = True
                    self.backend_name = "GStreamer RKMPP (H.264)"
                    return True
                self.cap.release()

        return False

    def _try_default(self) -> bool:
        """使用默认后端打开视频流"""
        # 清除 FFmpeg 选项，使用默认设置
        if "OPENCV_FFMPEG_CAPTURE_OPTIONS" in os.environ:
            # 保留 RTSP TCP 传输
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

        self.cap = cv2.VideoCapture(self.source)
        if self.cap.isOpened():
            self.using_hardware = False
            self.backend_name = "OpenCV Default"
            return True

        return False

    def _open(self):
        """打开视频流，按优先级尝试不同后端"""
        print(f"正在打开视频源: {self.source}")

        # 检查 RKMPP 可用性
        rkmpp_available = check_rkmpp_available()
        if rkmpp_available:
            print("✓ 检测到 RKMPP 硬件解码支持")
        else:
            print("! RKMPP 不可用，将使用软件解码")

        # 按优先级尝试
        success = False

        if rkmpp_available and self.config.backend in [
            DecoderBackend.RKMPP,
            DecoderBackend.FFMPEG,
        ]:
            print("尝试 FFmpeg RKMPP 硬件解码...")
            success = self._try_rkmpp_ffmpeg()

        if (
            not success
            and rkmpp_available
            and self.config.backend == DecoderBackend.GSTREAMER
        ):
            print("尝试 GStreamer RKMPP 硬件解码...")
            success = self._try_gstreamer()

        if not success:
            print("回退到默认解码器...")
            success = self._try_default()

        if success:
            print(f"✓ 视频流打开成功，后端: {self.backend_name}")
        else:
            print(f"✗ 无法打开视频流: {self.source}")

    def isOpened(self) -> bool:
        """检查视频流是否打开"""
        return self.cap is not None and self.cap.isOpened()

    def read(self) -> Tuple[bool, any]:
        """读取一帧"""
        if self.cap is None:
            return False, None
        return self.cap.read()

    def get(self, prop_id: int):
        """获取视频属性"""
        if self.cap is None:
            return 0
        return self.cap.get(prop_id)

    def set(self, prop_id: int, value):
        """设置视频属性"""
        if self.cap is not None:
            return self.cap.set(prop_id, value)
        return False

    def release(self):
        """释放视频流"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def reconnect(self) -> bool:
        """重新连接视频流"""
        self.release()
        self._open()
        return self.isOpened()

    def get_info(self) -> dict:
        """获取视频流信息"""
        if not self.isOpened():
            return {}

        return {
            "source": self.source,
            "backend": self.backend_name,
            "using_hardware": self.using_hardware,
            "codec": self.detected_codec.value if self.detected_codec else "unknown",
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self.cap.get(cv2.CAP_PROP_FPS),
        }


def create_rk3588_capture(
    source, backend: str = "rkmpp", codec: str = "auto", rtsp_transport: str = "tcp"
) -> RK3588VideoCapture:
    """
    创建 RK3588 优化的视频捕获对象

    Args:
        source: 视频源
        backend: 解码后端 (rkmpp, ffmpeg, gstreamer, default)
        codec: 编码格式 (auto, h264, hevc, vp9)
        rtsp_transport: RTSP 传输协议 (tcp, udp)

    Returns:
        RK3588VideoCapture: 视频捕获对象
    """
    # 解析后端
    backend_map = {
        "rkmpp": DecoderBackend.RKMPP,
        "ffmpeg": DecoderBackend.FFMPEG,
        "gstreamer": DecoderBackend.GSTREAMER,
        "default": DecoderBackend.DEFAULT,
    }

    # 解析编码
    codec_map = {
        "auto": VideoCodec.AUTO,
        "h264": VideoCodec.H264,
        "hevc": VideoCodec.H265,
        "h265": VideoCodec.H265,
        "vp9": VideoCodec.VP9,
    }

    config = RK3588DecoderConfig(
        backend=backend_map.get(backend.lower(), DecoderBackend.RKMPP),
        codec=codec_map.get(codec.lower(), VideoCodec.AUTO),
        rtsp_transport=rtsp_transport,
    )

    return RK3588VideoCapture(source, config)
