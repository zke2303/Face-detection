# Face Recognition NPU

基于 YOLOv8 + 旷视鸿图的人脸识别系统，支持 PyTorch 和 RKNN NPU 加速两种模式。

## 功能特性

- 🔍 **YOLOv8 人脸检测**：高精度实时检测
- 🚀 **NPU 加速**：支持瑞芯微 RK3588/RK3568 NPU 硬件推理
- 🎥 **RKMPP 硬件解码**：自动检测 H.264/H.265，支持 RKMPP FFmpeg 硬件视频解码
- 🔗 **旷视集成**：与旷视 Megcube 设备无缝对接，支持显示未识别人员的最佳匹配信心度
- 📹 **多路视频流**：支持 RTSP、USB 摄像头、视频文件，智能解码后端选择
- ⚡ **告警推送**：识别成功后自动推送告警
- 📊 **结果导出**：识别结果保存为 CSV
- 🔄 **自动回退**：硬件解码失败时自动切换软件解码

## 安装

```bash
# 基础安装
pip install -e .

# 带 PyTorch 支持 (开发环境)
pip install -e ".[pytorch]"

# RK3588 NPU 模式 (需在 RK3588 设备上安装)
# rknn-toolkit-lite2 需要手动从瑞芯微 SDK 安装
```

### 硬件要求

- **PyTorch 模式**: 支持 CUDA GPU 或 CPU
- **NPU 模式**: 瑞芯微 RK3588/RK3568/RK3566 系列芯片
- **硬件解码**: RKMPP 支持 (FFmpeg + RKMPP)

## 使用方法

### 命令行

```bash
# PyTorch 模式 (开发环境，自动硬件加速)
face-recognition \
  --model models/yolov8n-face-lindevs.pt \
  --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 \
  --megvii-ip 192.168.21.58 \
  --megvii-user admin \
  --megvii-pass Admin@123 \
  --yolo-conf-thresh 0.5 \
  --megvii-conf-thresh 0.7

# RK3588 NPU 模式 (自动 RKMPP 硬件解码)
face-recognition \
  --npu \
  --model models/yolov8n-face.rknn \
  --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 \
  --megvii-ip 192.168.21.58 \
  --megvii-user admin \
  --megvii-pass Admin@123 \
  --yolo-conf-thresh 0.5 \
  --megvii-conf-thresh 0.7 \
  --alarm-url http://192.168.18.159:10102/http_alarm_push \
  --device-sn M014100932303000372 \
  --device-name "人脸识别设备" \
  --alarm-verbose

# H.265 摄像头 (指定解码格式)
face-recognition \
  --npu \
  --decoder-codec hevc \
  --model models/yolov8n-face.rknn \
  --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 \
  --megvii-ip 192.168.21.58 \
  --megvii-user admin \
  --megvii-pass Admin@123

# 强制 H.264 解码 (解决 H.265 兼容性问题)
face-recognition \
  --npu \
  --force-h264 \
  --model models/yolov8n-face.rknn \
  --source rtsp://192.168.21.51:554/stream \
  --megvii-ip 192.168.21.58

# 禁用硬件解码 (使用软件解码)
face-recognition \
  --npu \
  --no-hw-decoder \
  --model models/yolov8n-face.rknn \
  --source rtsp://192.168.21.51:554/stream \
  --megvii-ip 192.168.21.58

# USB 摄像头
face-recognition \
  --npu \
  --source 0 \
  --model models/yolov8n-face.rknn \
  --megvii-ip 192.168.21.58
```

### 参数说明

#### 运行模式
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--npu`           | False                     | 启用 RK3588 NPU 加速               |
| `--target`        | `rk3588`                  | NPU 硬件平台（rk3588/rk3568/rk3566）|

#### 模型配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--model`         | `yolov8n-face.rknn`       | 模型文件路径                       |
| `--device`        | `None`                    | PyTorch 推理设备 (如 `cpu`, `cuda:0`) |
| `--input-size`    | `640`                     | 模型输入尺寸（0 表示使用原图尺寸） |

#### 检测配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--yolo-conf-thresh` | `0.5`                  | YOLO 人脸检测置信度阈值            |
| `--frontal-only`  | `True`                    | 仅检测正脸 (过滤侧脸)              |
| `--frontal-threshold` | `0.5`                 | 正脸判断阈值                       |

#### RK3588 硬件解码配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--decoder-backend`| `rkmpp`                 | 解码后端 (rkmpp, ffmpeg, gstreamer, default) |
| `--decoder-codec` | `auto`                    | 视频编码格式 (auto, h264, hevc)    |
| `--force-h264`    | False                     | 强制使用 H.264 解码 (解决 H.265 兼容性问题) |
| `--no-hw-decoder` | False                     | 禁用硬件解码 (使用软件解码)        |
| `--rtsp-transport`| `tcp`                     | RTSP 传输协议 (tcp, udp)           |

#### 视频流配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--source`        | `0`                       | 视频源（摄像头索引/文件路径/RTSP） |
| `--stream-name`   | `MainStream`              | 视频流名称                         |
| `--stream-backend`| `None`                    | 兼容旧版本的视频流后端参数         |

#### 旷视设备配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--megvii-ip`     | `192.168.1.100`           | 旷视设备 IP                        |
| `--megvii-user`   | `admin`                   | 旷视设备用户名                     |
| `--megvii-pass`   | `admin`                   | 旷视设备密码                       |
| `--megvii-port`   | `80`                      | 旷视设备端口                       |
| `--megvii-conf-thresh` | `0.7`                | 旷视人脸识别置信度阈值             |

#### 输出配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--output-dir`    | `faces_output`            | 输出目录                           |
| `--csv-output`    | `recognition_results.csv` | 识别结果 CSV 文件                  |
| `--max-workers`   | `4`                       | 并发处理线程数                     |

#### 告警推送配置
| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--alarm-url`     | 无                        | 告警服务器 URL                     |
| `--device-sn`     | `UNKNOWN_SN`              | 设备序列号                         |
| `--device-id`     | `1`                       | 设备 ID                            |
| `--device-name`   | `FaceRecognition_Device`  | 设备名称                           |
| `--alarm-verbose` | False                     | 启用详细告警日志                   |

### 多视频源

底层检测器支持同时处理多路视频流。通过 Python API 可添加多个视频源：

```python
from face_recognition_npu.detectors.yolo_detector import MultiStreamFaceDetectorYOLO

detector = MultiStreamFaceDetectorYOLO(output_dir="faces_output", model_path="model.pt")

# 添加多个视频流
detector.add_stream(stream_id=1, source="rtsp://cam1/stream", stream_name="Camera1")
detector.add_stream(stream_id=2, source="rtsp://cam2/stream", stream_name="Camera2")
detector.add_stream(stream_id=3, source=0, stream_name="USBCamera")

detector.start_detection_with_callback(on_face_detected)
```

> **注意**：当前 CLI 仅支持单个视频源，多视频源需通过 Python API 调用。

## RK3588 硬件加速配置

### 硬件状态检测

系统启动时会自动检测硬件加速支持：

```bash
# 运行任何命令时会显示硬件状态
face-recognition --npu --help
```

输出示例：
```
RK3588 硬件加速状态
==================================================
NPU (RKNN): ✓ 可用
  API 类型: lite
视频解码 (RKMPP): ✓ 可用
  支持的硬件编解码器:
    ✓ h264_rkmpp
    ✓ hevc_rkmpp
    ✓ vp9_rkmpp
==================================================
```

### 解码后端选择

1. **RKMPP (推荐)**: 完整的硬件解码支持
   ```bash
   face-recognition --npu --decoder-backend rkmpp
   ```

2. **FFmpeg RKMPP**: 兼容性更好的 FFmpeg 集成
   ```bash
   face-recognition --npu --decoder-backend ffmpeg
   ```

3. **GStreamer**: 适用于特殊管道需求
   ```bash
   face-recognition --npu --decoder-backend gstreamer
   ```

### 编码格式配置

- **auto** (默认): 自动检测 H.264/H.265
- **h264**: 强制 H.264 解码
- **hevc/h265**: 强制 H.265 解码

```bash
# 针对海康 H.265 摄像头
face-recognition --npu --decoder-codec hevc --source rtsp://...

# 针对大华 H.264 摄像头
face-recognition --npu --decoder-codec h264 --source rtsp://...
```

### 性能优化建议

1. **RTSP 传输**: 优先使用 TCP 传输以减少丢包
2. **编码格式**: 摄像头支持 H.265 时优先选择 H.265
3. **缓冲区**: 默认 1MB 缓冲区适合大多数场景
4. **低延迟**: 启用低延迟模式以减少检测延迟

## 项目结构

```
face_recognition_npu/
├── __init__.py
├── cli.py              # 命令行入口
├── config.py           # 配置数据类
├── detectors/
│   ├── yolo_detector.py    # PyTorch 检测器
│   └── rknn_detector.py    # RKNN NPU 检测器
├── recognizers/
│   └── megvii.py       # 旷视识别器
├── alarm/
│   └── pusher.py       # 告警推送
└── utils/              # 工具模块
    ├── __init__.py
    ├── rk3588_decoder.py   # RK3588 硬件解码工具
    └── ...
```

## 模型转换 (NPU)

```bash
# 1. 导出 ONNX (注意：opset 必须 ≤ 19，RKNN Toolkit 不支持更高版本)
yolo export model=yolov8n-face-lindevs.pt format=onnx opset=19 imgsz=640

# 2. 将 ONNX 文件拷贝到 tools/ 目录
cp yolov8n-face-lindevs.onnx tools/

# 3. 在 项目 目录下运行转换
python tools/convert_to_rknn.py
```

> **注意**：RKNN Toolkit 2.3.2 仅支持 ONNX opset ≤ 19，如遇到 `Unsupport onnx opset` 错误，请重新导出并指定 `opset=19`。

## 旷视盒子部署

### 连接设备

使用 **root** 用户通过 SSH 连接到旷视盒子：

```bash
ssh root@<盒子IP>
```

### 虚拟环境

盒子内预置了 RKNN 运行环境，使用以下命令管理：

```bash
# 激活虚拟环境
actrknn

# 退出虚拟环境
deact
```

### 运行示例

```bash
# 激活 RKNN 环境
actrknn

# 切换到项目目录
cd /home/admin/dev/face_detection

# NPU 模式 (推荐，硬件加速)
face-recognition \
  --npu \
  --model models/yolov8n-face.rknn \
  --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 \
  --megvii-ip 192.168.21.58 \
  --megvii-user admin \
  --megvii-pass Admin@123 \
  --yolo-conf-thresh 0.5 \
  --megvii-conf-thresh 0.7 \
  --alarm-url http://192.168.18.159:10102/http_alarm_push \
  --device-sn M014100932303000372 \
  --device-name "人脸识别设备" \
  --alarm-verbose

# PyTorch CPU 模式 (兼容模式)
face-recognition \
  --model models/yolov8n-face-lindevs.pt \
  --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 \
  --megvii-ip 192.168.21.58 \
  --megvii-user admin \
  --megvii-pass Admin@123 \
  --yolo-conf-thresh 0.5 \
  --megvii-conf-thresh 0.7 \
  --alarm-url http://192.168.18.159:10102/http_alarm_push \
  --device-sn M014100932303000372 \
  --device-name "人脸识别设备" \
  --alarm-verbose

# 退出虚拟环境
deact
```

## 故障排除

### 硬件解码相关

1. **RKMPP 不可用**
   ```
   错误：视频解码 (RKMPP): ✗ 不可用
   ```
   解决：确保在 RK3588 设备上运行，且 RKMPP 驱动正确安装

2. **H.265 解码错误 (PPS id out of range)**
   ```
   [hevc @ 0x...] PPS id out of range: 0
   [hevc @ 0x...] Could not find ref with POC
   ```
   解决：
   - 使用 `--force-h264` 参数强制使用 H.264 解码
   - 或使用 `--decoder-codec h264` 指定 H.264 格式
   - 检查摄像头是否支持 H.264 输出格式

3. **视频流打开失败**
   ```
   错误：无法打开视频流
   ```
   解决：
   - 检查 RTSP URL 是否正确
   - 尝试 `--rtsp-transport udp` 或 `tcp`
   - 使用 `--decoder-codec h264` 或 `hevc` 指定编码格式
   - 使用 `--no-hw-decoder` 切换到软件解码

4. **NPU 初始化失败**
   ```
   错误：初始化 RKNN 环境失败
   ```
   解决：
   - 确保 rknn-toolkit-lite2 已安装
   - 检查 RKNN 模型文件是否存在
   - 确认在 RK3588 设备上运行

### 性能优化

- **低 FPS**: 检查是否启用了硬件解码
- **高 CPU 使用**: 确认 NPU 模式正常工作
- **视频卡顿**: 尝试调整 `--rtsp-transport` 参数
- **检测延迟**: 使用 `--no-hw-decoder` 禁用硬件解码测试

## License

MIT
