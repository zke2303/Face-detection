"""
Face Recognition NPU - Setup Script
"""

from setuptools import setup, find_packages

setup(
    name="face_recognition_npu",
    version="1.0.0",
    description="YOLO + Megvii Face Recognition System with NPU Acceleration",
    author="Your Name",
    author_email="your.email@example.com",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "opencv-python>=4.5.0",
        "numpy>=1.19.0",
        "pandas>=1.3.0",
        "requests>=2.25.0",
        "urllib3>=1.26.0",
    ],
    extras_require={
        "pytorch": [
            "ultralytics>=8.0.0",
            "torch>=1.10.0",
        ],
        "rknn": [
            # rknn-toolkit-lite2 需要手动安装
        ],
    },
    entry_points={
        "console_scripts": [
            "face-recognition=face_recognition_npu.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
