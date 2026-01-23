"""
旷视鸿图分析盒人脸识别器

该模块封装了与旷视 Megcube 设备的通信逻辑，提供人脸搜索和识别功能。
"""

import cv2
import numpy as np
import requests
import urllib3
import json
import time
import base64
import hashlib
from dataclasses import dataclass
from typing import Optional

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


@dataclass
class FaceRecognizeResult:
    """人脸识别结果"""

    person_id: str
    person_name: str
    group_name: str
    group_id: str
    score: float
    image_data: str
    time_ms: int
    device_name: str


class MegviiMegcubeFaceRecognizer:
    """旷视鸿图分析盒人脸识别器"""

    def __init__(self, params: dict, verify_ssl: bool = False):
        self.session = requests.Session()
        self.session.verify = verify_ssl
        self.session_id = None
        self.sign_str = None
        self.login_time = None

        base_url = f"http://{params.get('DEVICE_IP')}:{params.get('DEVICE_PORT')}"
        self.base_url = base_url.rstrip("/")

        if not self.login(params.get("USERNAME"), params.get("PASSWORD")):
            raise Exception("登录失败，程序退出")

    def login(self, username: str, password: str) -> bool:
        """登录设备"""
        try:
            challenge_url = f"{self.base_url}/auth/login/challenge?username={username}"
            response = self.session.get(challenge_url)

            if response.status_code != 200:
                print(f"获取挑战码失败: HTTP {response.status_code}")
                return False

            challenge_data = response.json()
            if challenge_data.get("code") != 0:
                print(f"获取挑战码失败: {challenge_data.get('msg')}")
                return False

            data = challenge_data["data"]
            challenge = data["challenge"]
            salt = data["salt"]
            self.session_id = data["session_id"]
            self.login_time = int(time.time())

            encrypted_pwd = self._calculate_password(password, salt, challenge)

            login_url = f"{self.base_url}/auth/login"
            login_payload = {
                "session_id": self.session_id,
                "username": username,
                "password": encrypted_pwd,
            }

            response = self.session.post(login_url, json=login_payload)
            login_data = response.json()

            if login_data.get("code") != 0:
                print(f"登录失败: {login_data.get('message')}")
                return False

            self._generate_sign_str(username, password)
            print("登录成功!")
            return True

        except Exception as e:
            print(f"登录过程中发生错误: {e}")
            return False

    def _calculate_password(self, password: str, salt: str, challenge: str) -> str:
        raw = password + salt + challenge
        return hashlib.sha256(raw.encode()).hexdigest()

    def _generate_sign_str(self, username: str, password: str):
        raw = self.session_id + password + username
        md5_hash = hashlib.md5(raw.encode()).hexdigest()
        self.sign_str = md5_hash[:16]

    def _get_auth_headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "cookie": f"sessionID={self.session_id}",
        }

    def logout(self) -> bool:
        """登出"""
        if not self.session_id:
            return True

        try:
            logout_url = f"{self.base_url}/auth/logout"
            headers = self._get_auth_headers()
            response = self.session.get(logout_url, headers=headers)

            if response.status_code == 200:
                print("登出成功!")
                self.session_id = None
                self.sign_str = None
                self.login_time = None
                return True
            else:
                print(f"登出失败: HTTP {response.status_code}")
                return False

        except Exception as e:
            print(f"登出过程中发生错误: {e}")
            return False

    def search_face(
        self,
        image_data: bytes,
        search_params: Optional[dict] = None,
        confidence_threshold: float = 0.7,
    ) -> Optional[FaceRecognizeResult]:
        """人脸搜索接口 (1:N人脸识别)"""
        if not self.session_id:
            raise Exception("请先登录")

        if search_params is None:
            search_params = {
                "search_data": [
                    {
                        "face_data_type": "jpg",
                        "groups": [{"group_id": "1"}],
                        "liveness_enabled": False,
                        "feature_upload": False,
                        "face_num": 3,
                    }
                ]
            }

        search_url = f"{self.base_url}/face_manager/search_face"
        search_json = json.dumps(search_params)

        files = {
            "faces_info": (None, search_json, "application/json"),
            "face": ("face_image.jpg", image_data, "image/jpeg"),
        }

        headers = self._get_auth_headers()
        headers.pop("Content-Type", None)

        response = self.session.post(search_url, files=files, headers=headers)

        if response.status_code != 200:
            raise Exception(f"请求失败, HTTP Code: {response.status_code}")

        response_data = response.json()

        if response_data.get("code") != 0:
            raise Exception(f"请求失败: {response_data.get('message')}")

        person_result = None

        try:
            person_score = confidence_threshold * 100
            search_results = response_data.get("data", {}).get("search_result", [])

            if not search_results:
                return None

            search_result = search_results[0]
            persons = search_result.get("persons", [])

            if not persons:
                return None

            person = persons[0]
            person_actual_score = person.get("score", 0)

            if person_actual_score > person_score:
                person_result = FaceRecognizeResult(
                    person_id=person.get("person_id", ""),
                    person_name=person.get("person_name", ""),
                    group_name=person.get("groups", [{}])[0].get("group_name", "")
                    if person.get("groups")
                    else "",
                    group_id=person.get("groups", [{}])[0].get("group_id", "")
                    if person.get("groups")
                    else "",
                    score=person_actual_score / 100,
                    image_data=base64.b64encode(image_data).decode("utf-8"),
                    time_ms=int(time.time() * 1000),
                    device_name="",
                )
        except Exception as e:
            print(f"解析结果时发生异常: {e}")
            return None

        return person_result

    def recognize_faces(
        self, frame: np.ndarray, confidence_threshold: float = 0.7
    ) -> Optional[FaceRecognizeResult]:
        """从图像帧识别人脸"""
        success, encoded_image = cv2.imencode(".jpg", frame)
        if not success:
            return None
        image_data = encoded_image.tobytes()
        return self.search_face(image_data, confidence_threshold=confidence_threshold)

    def recognize_faces_from_file(
        self, image_path: str, confidence_threshold: float = 0.7
    ) -> Optional[FaceRecognizeResult]:
        """从文件识别人脸"""
        with open(image_path, "rb") as f:
            image_data = f.read()
        return self.search_face(image_data, confidence_threshold=confidence_threshold)
