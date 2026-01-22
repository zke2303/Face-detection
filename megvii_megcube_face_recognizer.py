import cv2
import numpy as np
import requests
import urllib3
import json
import time
import base64
import hashlib
from typing import Any, Optional

from face_recognizer import FaceRecognizer, FaceRecognizeResult

# 禁用SSL警告（如果使用HTTPS）
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class MegviiMegcubeFaceRecognizer(FaceRecognizer):
    """
    旷视鸿图分析盒人脸识别器
    """

    def __init__(self, params: dict, verify_ssl: bool = False):
        self.session = requests.Session()
        self.session.verify = verify_ssl
        self.session_id = None
        self.sign_str = None
        self.login_time = None

        base_url = f'http://{params.get("DEVICE_IP")}:{params.get("DEVICE_PORT")}'
        self.base_url = base_url.rstrip('/')

        # 登录
        if not self.login(params.get("USERNAME"), params.get("PASSWORD")):
            raise Exception("登录失败，程序退出")

    def login(self, username: str, password: str) -> bool:
        """
        登录设备

        Args:
            username: 用户名
            password: 密码

        Returns:
            bool: 登录是否成功
        """
        try:
            # 1. 获取挑战码和盐值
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

            # 2. 计算加密密码并登录
            encrypted_pwd = self._calculate_password(password, salt, challenge)

            login_url = f"{self.base_url}/auth/login"
            login_payload = {
                "session_id": self.session_id,
                "username": username,
                "password": encrypted_pwd
            }

            response = self.session.post(login_url, json=login_payload)
            login_data = response.json()

            if login_data.get("code") != 0:
                print(f"登录失败: {login_data.get('message')}")
                return False

            # 3. 生成签名字符串
            self._generate_sign_str(username, password)
            print("登录成功!")
            return True

        except Exception as e:
            print(f"登录过程中发生错误: {e}")
            return False

    def _calculate_password(self, password: str, salt: str, challenge: str) -> str:
        """计算加密密码"""
        raw = password + salt + challenge
        return hashlib.sha256(raw.encode()).hexdigest()

    def _generate_sign_str(self, username: str, password: str):
        """生成签名字符串"""
        raw = self.session_id + password + username
        md5_hash = hashlib.md5(raw.encode()).hexdigest()
        self.sign_str = md5_hash[:16]

    def _get_auth_headers(self) -> dict[str, str]:
        """获取认证头"""
        headers = {
            "Content-Type": "application/json",
            "cookie": f"sessionID={self.session_id}"
        }
        return headers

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

    def search_face(self, image_data: bytes, search_params: Optional[dict] = None, confidence_threshold: float = 0.7) -> FaceRecognizeResult:
        """
        人脸搜索接口 (1:N人脸识别)

        Args:
            image_data: 人脸图片数据（bytes）
            search_params: 搜索参数

        Returns:
            dict: 搜索结果
        """
        if not self.session_id:
            raise Exception("请先登录")

        # 默认搜索参数
        if search_params is None:
            search_params = {
                "search_data": [{
                    "face_data_type": "jpg",
                    "groups": [{"group_id": "1"}],
                    "liveness_enabled": False,
                    "feature_upload": False,
                    "face_num": 3
                }]
            }

        # 接口地址
        search_url = f"{self.base_url}/face_manager/search_face"

        # 将搜索参数转换为JSON字符串
        search_json = json.dumps(search_params)

        # 构建表单数据
        files = {
            "faces_info": (None, search_json, "application/json"),
            "face": ("face_image.jpg", image_data, "image/jpeg")
        }

        headers = self._get_auth_headers()
        headers.pop("Content-Type", None)

        # 使用POST方法
        response = self.session.post(search_url, files=files, headers=headers)

        if response.status_code != 200:
            raise Exception("请求失败, HTTP Code: {response.status_code}")

        response_data = response.json()
        # print(response_data)

        if response_data.get("code") != 0:
            raise Exception(f'请求失败, error_code: {response_data.get("code")}, message: {response_data.get("message")}')

        person_result = None

        # 解析搜索结果
        try:
            person_score = confidence_threshold * 100
            search_results = response_data.get("data", {}).get("search_result", [])
            
            # 检查是否有搜索结果
            if not search_results:
                print(f"  [调试] 未找到任何搜索结果")
                return None
            
            search_result = search_results[0]
            persons = search_result.get("persons", [])
            
            # 检查是否有匹配的人员
            if not persons:
                print(f"  [调试] 未找到匹配人员")
                return None
            
            person = persons[0]
            person_actual_score = person.get("score", 0)
            
            print(f"  [调试] 最佳匹配分数: {person_actual_score}, 阈值: {person_score}")
            
            if person_actual_score > person_score:
                person_result = FaceRecognizeResult(
                    person_id=person.get("person_id", ""),
                    person_name=person.get("person_name", ""),
                    group_name=person.get("groups", [{}])[0].get("group_name", "") if person.get("groups") else "",
                    group_id=person.get("groups", [{}])[0].get("group_id", "") if person.get("groups") else "",
                    confidence_threshold=person_actual_score/100,
                    image_data=base64.b64encode(image_data).decode("utf-8"),
                    time_ms=int(time.time() * 1000),
                    device_name="",
                )
            else:
                print(f"  [调试] 分数不足: {person_actual_score} <= {person_score}")
        except IndexError as e:
            print(f"  [错误] 解析结果时索引错误: {e}")
            return None
        except Exception as e:
            print(f"  [错误] 解析结果时发生异常: {e}")
            return None

        return person_result

    def get_name(self) -> str:
        return "MegviiMegcubeFaceMatcher"

    def recognize_faces(self, frame: np.ndarray, confidence_threshold: float = 0.7) -> list[FaceRecognizeResult]:
        # 将图像编码为 JPEG 格式
        success, encoded_image = cv2.imencode('.jpg', frame)
        if not success:
            return []

        # 转换为 bytes
        image_data = encoded_image.tobytes()

        return self.search_face(image_data, confidence_threshold=confidence_threshold)

    def recognize_faces_from_file(self, image_path: str, confidence_threshold: float = 0.7) -> list[FaceRecognizeResult]:
        with open(image_path, 'rb') as f:
            image_data = f.read()
        return self.search_face(image_data, confidence_threshold=confidence_threshold)
