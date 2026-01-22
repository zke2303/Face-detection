import numpy as np
from pydantic import BaseModel, Field


class FaceRecognizeResult(BaseModel):
    """人脸匹配结果"""
    person_id : str = Field(description='人员ID')
    person_name : str = Field(description='人员名称')
    group_name : str = Field(description='人员分组名')
    group_id : str = Field(description='人员分组ID')
    confidence_threshold: float = Field(description='人脸匹配阈值')
    image_data: str = Field(description='人脸图片BASE64数据')
    time_ms: int = Field(description='处理时间（毫秒）')
    device_name : str = Field(description='设备名称')


class FaceRecognizer:
    """
    人脸识别器基类
    """
    def __init__(self):
        self.detection_count = 0

    def get_name(self) -> str:
        """获取识别器名称"""
        raise NotImplementedError

    def recognize_faces(self, frame: np.ndarray, confidence_threshold: float = 0.7) -> FaceRecognizeResult:
        """
        匹配帧中的人脸

        Args:
            frame: 输入帧

        Returns:
            人脸结果列表
        """
        raise NotImplementedError

    def recognize_faces_from_file(self, image_path: str, confidence_threshold: float = 0.7) -> FaceRecognizeResult:
        """
        匹配文件中的人脸

        Args:
            image_path: 图片路径

        Returns:
            人脸结果列表
        """
        raise NotImplementedError
