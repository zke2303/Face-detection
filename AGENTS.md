# Agent Guidelines for Face Recognition NPU Project

This repository contains a face recognition system supporting both NPU (RKNN) and PyTorch acceleration.
It uses YOLOv8 for face detection and integrates with Megvii (Face++) devices for face recognition.

## 1. Build, Lint, and Test

### Installation
```bash
# Install in editable mode with core dependencies
pip install -e .

# Install optional dependencies for PyTorch/CUDA mode
pip install -e ".[pytorch]"
# OR manually:
pip install ultralytics torch

# For RKNN NPU mode (Rockchip hardware only)
# rknn-toolkit-lite2 must be installed manually from Rockchip SDK
```

### Linting
The project follows PEP 8 conventions. Recommended linters:
```bash
# Using ruff (preferred)
ruff check .
ruff check face_recognition_npu/

# Using flake8
flake8 .
```

### Testing
Currently, no automated test suite exists. Verification is done by running the application.

**Manual verification commands:**
```bash
# PyTorch mode (easier for dev environment, no special hardware needed)
python -m face_recognition_npu.cli \
    --source 0 \
    --yolo-conf-thresh 0.5 \
    --megvii-conf-thresh 0.7 \
    --megvii-ip 192.168.1.100 \
    --megvii-pass your_password

# NPU mode (requires Rockchip RKNN hardware)
python -m face_recognition_npu.cli \
    --npu \
    --model yolov8n-face.rknn \
    --target rk3588 \
    --megvii-ip 192.168.1.100 \
    --megvii-pass your_password
```

**If adding tests in the future:**
- Create a `tests/` directory at the project root
- Use `pytest` as the test framework
- Name test files `test_*.py`
- Run a single test: `pytest tests/test_file.py::test_function_name -v`
- Run all tests: `pytest tests/ -v`

---

## 2. Code Style & Conventions

### Language
- **Code:** English (variable names, function names, etc.)
- **Docstrings & Comments:** Chinese (required for all public functions/classes)

### Formatting
- Indentation: 4 spaces (no tabs)
- Max line length: 100 characters (soft limit)
- Follow PEP 8 guidelines

### Imports
Order imports in the following groups, separated by blank lines:
1. Standard library (`os`, `sys`, `typing`, `dataclasses`, `time`, `threading`)
2. Third-party libraries (`cv2`, `numpy`, `pandas`, `requests`, `torch`)
3. Local application imports (`from .config import ...`, `from .detectors import ...`)

Example:
```python
import os
import time
from datetime import datetime
from typing import List, Optional, Dict, Any

import cv2
import numpy as np
import pandas as pd

from .config import DetectorConfig, MegviiConfig
from .recognizers.megvii import MegviiMegcubeFaceRecognizer
```

### Type Hints
Extensive use of type hints is **required** for:
- All function parameters
- All function return values
- Class attributes where appropriate

```python
def recognize_on_device(
    self, device_name: str, face_img: np.ndarray, confidence_threshold: float
) -> tuple[str, Optional[FaceRecognizeResult]]:
    ...
```

### Data Structures
- Use `@dataclass` for configuration and structured data objects
- Prefer explicit schemas over unstructured dictionaries
- See `face_recognition_npu/config.py` for reference implementations

### Naming Conventions
| Type | Convention | Example |
|------|------------|---------|
| Classes | PascalCase | `MegviiDeviceManager`, `YOLOConfig` |
| Functions/Methods | snake_case | `recognize_on_device`, `detect_faces` |
| Variables | snake_case | `face_img`, `conf_threshold` |
| Constants | UPPER_CASE | `FACE_EXPAND_PIXELS`, `RKNN_AVAILABLE` |
| Private members | Leading underscore | `_lock`, `_init_devices` |

### Error Handling
- Use `try...except` blocks for:
  - Network operations (Megvii device connections, HTTP requests)
  - Hardware interactions (video capture, NPU inference)
  - File I/O operations
- Log errors with clear prefixes:
  - `✓` for success
  - `✗` for failure
  - `!` for warnings
  - `[!]` for error details

```python
try:
    result = recognizer.recognize_faces(frame=face_img, confidence_threshold=0.7)
    print(f"  ✓ {device_name} 识别成功")
except Exception as e:
    print(f"  ✗ {device_name} 识别失败: {e}")
```

### Documentation Example
```python
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class FaceRecognizeResult:
    """人脸识别结果数据类"""
    person_id: str
    person_name: str
    score: float

def process_frame(frame: np.ndarray, conf_threshold: float = 0.5) -> Optional[FaceRecognizeResult]:
    """
    处理视频帧并进行人脸识别。

    Args:
        frame: 输入的 OpenCV 图像数组 (BGR格式)
        conf_threshold: 置信度阈值，默认0.5

    Returns:
        FaceRecognizeResult 对象，如果未识别到人脸则返回 None
    """
    pass
```

---

## 3. Architecture Overview

```
face_recognition_npu/
├── cli.py              # 命令行入口，参数解析和主循环
├── config.py           # 配置数据类 (MegviiConfig, YOLOConfig, etc.)
├── detectors/
│   ├── yolo_detector.py    # PyTorch/CUDA 模式检测器
│   └── rknn_detector.py    # RKNN NPU 模式检测器
├── recognizers/
│   └── megvii.py           # 旷视设备 API 封装
├── alarm/
│   └── pusher.py           # 告警推送客户端
└── utils/                  # 工具函数
```

### Key Classes
- `MegviiDeviceManager` (cli.py:22): 管理多个旷视设备连接
- `MultiStreamFaceDetectorYOLO` (yolo_detector.py:29): PyTorch 多流检测器
- `MultiStreamFaceDetectorRKNN` (rknn_detector.py:170): RKNN NPU 多流检测器
- `MegviiMegcubeFaceRecognizer` (megvii.py:35): 旷视设备 API 客户端
- `AlarmPusher` (pusher.py:14): 告警推送客户端

---

## 4. Specific Rules

### Dependencies
- Do not add heavy dependencies without user approval
- Core deps: `opencv-python`, `numpy`, `pandas`, `requests`
- Optional deps: `ultralytics`, `torch` (PyTorch mode), `rknn-toolkit-lite2` (NPU mode)

### Path Handling
- Use `os.path` or `pathlib.Path` for file path operations
- Primary target platform: Linux (RK3588/RK3568)

### Thread Safety
- Use `threading.Lock` for shared resources
- Use `queue.Queue` for inter-thread communication
- Video capture runs in separate daemon threads

### Hardware Acceleration
- NPU mode: RKNN runtime with `rknnlite` or `rknn` API
- Video decoding: Prefer hardware backends (VAAPI, RKMPP, CUDA)
- Set `OPENCV_FFMPEG_CAPTURE_OPTIONS` for RTSP transport options
