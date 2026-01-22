# Face Recognition NPU

基于 YOLOv8 + 旷视鸿图的人脸识别系统，支持 PyTorch 和 RKNN NPU 加速两种模式。

## 功能特性

- 🔍 **YOLOv8 人脸检测**：高精度实时检测
- 🚀 **NPU 加速**：支持瑞芯微 RK3588/RK3568 NPU
- 🔗 **旷视集成**：与旷视 Megcube 设备无缝对接
- 📹 **多路视频流**：支持 RTSP、USB 摄像头、视频文件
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
face-recognition --model models/yolov8n-face-lindevs.pt --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 --megvii-ip 192.168.21.58 --megvii-pass Admin@123 --input-size=0 --conf-thresh=0.7

# NPU 模式
face-recognition --npu --model models/yolov8n-face.rknn --source rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101 --megvii-ip 192.168.21.58 --megvii-pass Admin@123 --input-size=0 --conf-thresh=0.7
```

### 参数说明

| 参数            | 默认值              | 说明                               |
| --------------- | ------------------- | ---------------------------------- |
| `--npu`         | False               | 启用 NPU 加速                      |
| `--model`       | `yolov8n-face.rknn` | 模型文件路径                       |
| `--source`      | `0`                 | 视频源                             |
| `--megvii-ip`   | 必填                | 旷视设备 IP                        |
| `--megvii-pass` | 必填                | 旷视设备密码                       |
| `--conf-thresh` | `0.5`               | 检测置信度阈值                     |
| `--input-size`  | `640`               | 模型输入尺寸（0 表示使用原图尺寸） |
| `--output-dir`  | `faces_output`      | 输出目录                           |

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
└── alarm/
    └── pusher.py       # 告警推送
```

## 模型转换 (NPU)

```bash
# 1. 导出 ONNX
yolo export model=yolov8n-face.pt format=onnx imgsz=640

# 2. 转换 RKNN
python tools/convert_to_rknn.py
```

## License

MIT
