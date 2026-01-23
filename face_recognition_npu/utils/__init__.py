"""
工具模块

提供 RK3588 硬件加速相关的工具函数和类。
"""

from .rk3588_decoder import (
    # 枚举类
    VideoCodec,
    DecoderBackend,
    # 配置类
    RK3588DecoderConfig,
    # 核心类
    RK3588VideoCapture,
    # 工具函数
    check_rkmpp_available,
    check_ffmpeg_rkmpp_codecs,
    probe_stream_codec,
    build_ffmpeg_options,
    build_gstreamer_pipeline,
    create_rk3588_capture,
)

__all__ = [
    # 枚举类
    "VideoCodec",
    "DecoderBackend",
    # 配置类
    "RK3588DecoderConfig",
    # 核心类
    "RK3588VideoCapture",
    # 工具函数
    "check_rkmpp_available",
    "check_ffmpeg_rkmpp_codecs",
    "probe_stream_codec",
    "build_ffmpeg_options",
    "build_gstreamer_pipeline",
    "create_rk3588_capture",
]
