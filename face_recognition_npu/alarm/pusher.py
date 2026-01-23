"""
告警推送模块

用于向服务器推送人脸识别告警信息。
"""

import requests
import json
import time
from typing import Optional, Dict, Any
from pathlib import Path


class AlarmPusher:
    """告警推送客户端"""

    def __init__(
        self,
        server_url: str,
        device_sn: str,
        device_id: int,
        device_name: str,
        verbose: bool = False,
    ):
        """
        初始化告警推送客户端

        Args:
            server_url: 服务器地址
            device_sn: 设备序列号
            device_id: 设备ID
            device_name: 设备名称
            verbose: 是否打印详细日志
        """
        self.server_url = server_url
        self.device_sn = device_sn
        self.device_id = device_id
        self.device_name = device_name
        self.verbose = verbose

    def _log(self, message: str):
        if self.verbose:
            print(message)

    def _build_alarm_info(
        self,
        person_uuid: str,
        person_name: str,
        face_score: float,
        include_background: bool = False,
    ) -> Dict[str, Any]:
        """构建 alarm_info JSON 数据"""
        faces = [
            {
                "recognition_info": [
                    {
                        "person_uuid": person_uuid,
                        "person_name": person_name,
                        "face_score": face_score,
                    }
                ]
            }
        ]

        # faces[1] 存放原图（背景图）信息
        if include_background:
            faces.append({"type": "background", "description": "原始帧图像"})

        return {
            "global_info": {"time_ms": str(int(time.time() * 1000))},
            "additional": {
                "device_id": self.device_id,
                "device_name": self.device_name,
            },
            "faces": faces,
        }

    def push_alarm(
        self,
        person_uuid: str,
        person_name: str,
        face_score: float,
        face_image_path: str,
        background_image_path: Optional[str] = None,
    ) -> Optional[requests.Response]:
        """推送告警信息到服务器"""
        face_path = Path(face_image_path)
        if not face_path.exists():
            self._log(f"人脸图片不存在: {face_image_path}")
            return None

        if background_image_path:
            bg_path = Path(background_image_path)
            if not bg_path.exists():
                self._log(f"背景图片不存在: {background_image_path}")
                background_image_path = None

        # 判断是否有背景图
        has_background = background_image_path is not None

        alarm_info = self._build_alarm_info(
            person_uuid, person_name, face_score, include_background=has_background
        )

        data = {
            "sn": self.device_sn,
            "alarm_info": json.dumps(alarm_info, ensure_ascii=False),
        }

        files = []

        try:
            # faces[0] - 人脸图片
            files.append(("picture", open(face_image_path, "rb")))

            # faces[1] - 原图（背景图）
            if background_image_path:
                files.append(("picture", open(background_image_path, "rb")))
            else:
                # 如果没有背景图，使用人脸图片作为备用
                files.append(("picture", open(face_image_path, "rb")))

            self._log(f"  → 推送告警: {person_name} ({person_uuid})")

            response = requests.post(self.server_url, data=data, files=files, timeout=5)
            self._log(f"     状态码: {response.status_code}")

            response.raise_for_status()
            return response

        except requests.exceptions.ConnectionError:
            self._log(f"  ✗ 告警推送失败: 无法连接到服务器 ({self.server_url})")
            return None
        except requests.exceptions.Timeout:
            self._log(f"  ✗ 告警推送失败: 连接超时")
            return None
        except Exception as e:
            self._log(f"  ! 告警推送失败: {e}")
            return None
        finally:
            for _, file in files:
                try:
                    file.close()
                except:
                    pass
