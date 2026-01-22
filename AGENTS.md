# Agent Guidelines for Face Recognition NPU Project

This repository contains a face recognition system supporting both NPU (RKNN) and PyTorch acceleration.

## 1. Build, Lint, and Test

### Installation
The project is a standard Python package.
```bash
# Install in editable mode with dependencies
pip install -e .

# Install optional dependencies for PyTorch mode
pip install ultralytics torch
```

### Linting
The project follows standard Python PEP 8 conventions.
```bash
# Recommended linting (if ruff is installed)
ruff check .

# Or using flake8
flake8 .
```

### Testing
Currently, there is no automated test suite. Verification is done by running the application against a video source.

**To verify the application:**
```bash
# Run with default camera (ID 0) in PyTorch mode (easier for dev environment)
python -m face_recognition_npu.cli --source 0 --yolo-conf-thresh 0.5 --megvii-conf-thresh 0.7 --megvii-ip 192.168.1.100 --megvii-pass your_password

# Run in NPU mode (requires RKNN hardware and setup)
python -m face_recognition_npu.cli --npu --model yolov8n-face.rknn --megvii-ip ...
```

**If adding tests:**
- Create a `tests/` directory at the project root.
- Use `pytest`.
- Name files `test_*.py`.

## 2. Code Style & Conventions

### General
- **Language:** Code is in English, but **Docstrings and Comments must be in Chinese**.
- **Formatting:** 4 spaces for indentation. Follow PEP 8.
- **Type Hints:** Extensive use of type hints is required for function arguments and return values.

### Imports
Order imports as follows:
1. Standard library (`os`, `sys`, `typing`, `dataclasses`)
2. Third-party libraries (`cv2`, `numpy`, `pandas`)
3. Local application imports (`from .config import ...`)

### Data Structures
- Use `@dataclass` for configuration and data objects (see `face_recognition_npu/config.py`).
- Prefer explicit schemas over unstructured dictionaries.

### Naming Conventions
- Classes: `PascalCase` (e.g., `MegviiDeviceManager`, `YOLOConfig`)
- Functions/Variables: `snake_case` (e.g., `recognize_on_device`, `face_img`)
- Constants: `UPPER_CASE`

### Error Handling
- Use `try...except` blocks for network operations (Megvii device connection) and hardware interactions.
- Log errors to console using `print` (current convention) with clear prefixes like `[!]` or `✗`.

### Documentation Example
```python
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class UserInfo:
    """用户信息数据类"""
    user_id: str
    name: str

def process_image(image: np.ndarray) -> Optional[UserInfo]:
    """
    处理输入图像并提取用户信息。
    
    Args:
        image: 输入的 OpenCV 图像数组
        
    Returns:
        UserInfo 对象或 None (如果未找到)
    """
    pass
```

## 3. Architecture Overview
- **CLI (`cli.py`):** Entry point, handles argument parsing and main loop.
- **Config (`config.py`):** Centralized configuration using dataclasses.
- **Detectors (`detectors/`):** Handles face detection (YOLO/RKNN).
- **Recognizers (`recognizers/`):** Handles face recognition (Megvii API).
- **Alarm (`alarm/`):** Handles external notifications.

## 4. Specific Rules
- **Dependencies:** Do not add new heavy dependencies without user approval.
- **Path Handling:** Use `os.path` or `pathlib` for cross-platform compatibility, though Linux is the primary target.
