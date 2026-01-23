# Face Recognition NPU

基于 YOLOv8 + 旷视鸿图的人脸识别系统，支持 PyTorch 和 RKNN NPU 加速两种模式。

## 功能特性

- 🔍 **YOLOv8 人脸检测**：高精度实时检测
- 🚀 **NPU 加速**：支持瑞芯微 RK3588/RK3568 NPU
- 🔗 **旷视集成**：与旷视 Megcube 设备无缝对接，支持显示未识别人员的最佳匹配置信度
- 📹 **多路视频流**：支持 RTSP、USB 摄像头、视频文件，支持硬解加速
- ⚡ **告警推送**：识别成功后自动推送告警
- 📊 **结果导出**：识别结果保存为 CSV

## 安装

```bash
# 基础安装
pip install -e .

# 带 PyTorch 支持
pip install -e ".[pytorch]"
```

## 使用方法

### 命令行

```bash
# PyTorch 模式
face-recognition --model models/yolov8n-face-lindevs.pt --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 --megvii-ip 192.168.21.58 --megvii-pass Admin@123 --input-size=0 --yolo-conf-thresh=0.7 --megvii-conf-thresh=0.7

# NPU 模式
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

# 带告警推送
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
```

### 参数说明

| 参数              | 默认值                    | 说明                               |
| ----------------- | ------------------------- | ---------------------------------- |
| `--npu`           | False                     | 启用 NPU 加速                      |
| `--target`        | `rk3588`                  | NPU 硬件平台（rk3588/rk3568）      |
| `--model`         | `yolov8n-face.rknn`       | 模型文件路径                       |
| `--device`        | `None`                    | PyTorch 推理设备 (如 `cpu`, `cuda:0`) |
| `--yolo-conf-thresh` | `0.5`                  | YOLO 人脸检测置信度阈值            |
| `--megvii-conf-thresh` | `0.7`                | 旷视人脸识别置信度阈值             |
| `--frontal-only`  | `True`                    | 仅检测正脸 (过滤侧脸)              |
| `--frontal-threshold` | `0.5`                 | 正脸判断阈值                       |
| `--input-size`    | `640`                     | 模型输入尺寸（0 表示使用原图尺寸） |
| `--source`        | `0`                       | 视频源（摄像头索引/文件路径/RTSP） |
| `--stream-name`   | `MainStream`              | 视频流名称                         |
| `--stream-backend`| `None`                    | 视频流硬解后端 (如 `vaapi`, `cuda`, `dxva2`) |
| `--max-workers`   | `4`                       | 并发处理线程数                     |
| `--megvii-ip`     | `192.168.1.100`           | 旷视设备 IP                        |
| `--megvii-user`   | `admin`                   | 旷视设备用户名                     |
| `--megvii-pass`   | `admin`                   | 旷视设备密码                       |
| `--megvii-port`   | `80`                      | 旷视设备端口                       |
| `--output-dir`    | `faces_output`            | 输出目录                           |
| `--csv-output`    | `recognition_results.csv` | 识别结果 CSV 文件                  |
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

## 项目结构

```
face_recognition_npu/
├── __init__.py
├── cli.py              # 命令行入口
├── config.py           # 配置数据类
├── detectors/
│   ├── yolo_detector.py    # PyTorch 检测器
│   └── rknn_detector.py    # RKNN 检测器
├── recognizers/
│   └── megvii.py       # 旷视识别器
├── alarm/
│   └── pusher.py       # 告警推送
└── utils/              # 工具模块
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
# 激活环境
actrknn

# 运行人脸识别（CPU 模式）
cd /home/admin/dev/face_detection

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
```

## License

MIT
