import requests
import json
import time
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path


class AlarmPusher:
    """
    告警推送客户端
    
    用于向服务器推送人脸识别告警信息，支持 multipart/form-data 格式上传。
    """
    
    def __init__(self, server_url: str, device_sn: str, device_id: int, device_name: str, verbose: bool = True):
        """
        初始化告警推送客户端
        
        参数：
            server_url: 服务器地址，例如 "http://192.168.21.47:10102/http_alarm_push"
            device_sn: 设备序列号
            device_id: 设备ID
            device_name: 设备名称
            verbose: 是否打印详细日志，默认为 True
        """
        self.server_url = server_url
        self.device_sn = device_sn
        self.device_id = device_id
        self.device_name = device_name
        self.verbose = verbose
    
    def _log(self, message: str):
        """打印日志（如果启用了 verbose）"""
        if self.verbose:
            print(message)
    
    def _build_alarm_info(self, person_uuid: str, person_name: str, face_score: float) -> Dict[str, Any]:
        """
        构建 alarm_info JSON 数据
        
        参数：
            person_uuid: 人员UUID
            person_name: 人员姓名
            face_score: 人脸评分
            
        返回：
            alarm_info 字典
        """
        return {
            "global_info": {
                "time_ms": str(int(time.time() * 1000))
            },
            "additional": {
                "device_id": self.device_id,
                "device_name": self.device_name
            },
            "faces": [
                {
                    "recognition_info": [
                        {
                            "person_uuid": person_uuid,
                            "person_name": person_name,
                            "face_score": face_score
                        }
                    ]
                }
            ]
        }
    
    def push_alarm(
        self, 
        person_uuid: str, 
        person_name: str, 
        face_score: float,
        face_image_path: str,
        background_image_path: Optional[str] = None
    ) -> requests.Response:
        """
        推送告警信息到服务器
        
        参数：
            person_uuid: 人员UUID
            person_name: 人员姓名
            face_score: 人脸评分
            face_image_path: 人脸图片路径（小图）
            background_image_path: 背景图片路径（大图，可选）
            
        返回：
            requests.Response 对象
            
        异常：
            FileNotFoundError: 图片文件不存在
            requests.RequestException: 网络请求失败
        """
        # 验证文件是否存在
        face_path = Path(face_image_path)
        if not face_path.exists():
            raise FileNotFoundError(f"人脸图片不存在: {face_image_path}")
        
        if background_image_path:
            bg_path = Path(background_image_path)
            if not bg_path.exists():
                raise FileNotFoundError(f"背景图片不存在: {background_image_path}")
        
        # 构建 alarm_info JSON 数据
        alarm_info = self._build_alarm_info(person_uuid, person_name, face_score)
        
        # 准备 multipart/form-data 请求数据
        data = {
            'sn': self.device_sn,
            'alarm_info': json.dumps(alarm_info, ensure_ascii=False)
        }
        
        # 准备文件字段（picture数组：index0是小图，index1是大图）
        files = []
        
        try:
            # 添加人脸小图
            files.append(('picture', open(face_image_path, 'rb')))
            
            # 添加背景大图（如果没有，使用相同的图片）
            if background_image_path:
                files.append(('picture', open(background_image_path, 'rb')))
            else:
                files.append(('picture', open(face_image_path, 'rb')))
            
            # 打印调试信息
            self._log("=" * 50)
            self._log(f"推送告警信息:")
            self._log(f"  设备SN: {data['sn']}")
            self._log(f"  人员: {person_name} ({person_uuid})")
            self._log(f"  人脸评分: {face_score}")
            self._log(f"  图片数量: {len(files)}")
            self._log(f"  alarm_info: {data['alarm_info']}")
            
            # 发送请求
            response = requests.post(self.server_url, data=data, files=files)
            
            # 打印响应信息
            self._log(f"\n响应结果:")
            self._log(f"  状态码: {response.status_code}")
            self._log(f"  响应内容: {response.text if response.text else '(空)'}")
            self._log("=" * 50)
            
            # 检查响应状态
            response.raise_for_status()
            
            return response
            
        finally:
            # 确保关闭所有文件
            for _, file in files:
                try:
                    file.close()
                except:
                    pass


# 便捷函数：快速推送告警（保持向后兼容）
def push_alarm(
    url: str,
    device_sn: str,
    device_id: int,
    device_name: str,
    person_uuid: str,
    person_name: str,
    face_score: float,
    face_image_path: str,
    background_image_path: Optional[str] = None,
    verbose: bool = True
) -> requests.Response:
    """
    快速推送告警信息（便捷函数）
    
    参数：
        url: 服务器地址
        device_sn: 设备序列号
        device_id: 设备ID
        device_name: 设备名称
        person_uuid: 人员UUID
        person_name: 人员姓名
        face_score: 人脸评分
        face_image_path: 人脸图片路径（小图）
        background_image_path: 背景图片路径（大图，可选）
        verbose: 是否打印详细日志
        
    返回：
        requests.Response 对象
    """
    pusher = AlarmPusher(url, device_sn, device_id, device_name, verbose)
    return pusher.push_alarm(person_uuid, person_name, face_score, face_image_path, background_image_path)


if __name__ == "__main__":
    # 方式1: 使用类（推荐，适合多次调用）
    pusher = AlarmPusher(
        server_url="http://192.168.18.159:10102/http_alarm_push",
        device_sn="M014100932303000372",
        device_id=7,
        device_name="测试2",
        verbose=True
    )
    
    response = pusher.push_alarm(
        person_uuid="2013871437133357058",
        person_name="程伟源",
        face_score=85.4124,
        face_image_path="./faces_with_recognition/网络摄像头_face_2_20260120_170354_437079.jpg",
        background_image_path='./faces_with_recognition/N48M20S608_6243910_1_6906_1526_704_1766_984_57.99.jpg'
    )
    
    # 方式2: 使用便捷函数（适合单次调用）
    # response = push_alarm(
    #     url="http://192.168.18.159:10102/http_alarm_push",
    #     device_sn="M014100932303000372",
    #     device_id=7,
    #     device_name="测试2",
    #     person_uuid="2013523986664849409",
    #     person_name="程伟源",
    #     face_score=85.4124,
    #     face_image_path="./faces_with_recognition/网络摄像头_face_2_20260120_170354_437079.jpg",
    #     background_image_path='./faces_with_recognition/N48M20S608_6243910_1_6906_1526_704_1766_984_57.99.jpg'
    # )