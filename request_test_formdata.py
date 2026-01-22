import requests
import time
from datetime import datetime

def post_form(url, data):
    # 发送 form-data 格式数据
    print(f"发送的数据: {data}")
    response = requests.post(url, data=data)
    print(f"状态码: {response.status_code}")
    print(f"响应头: {response.headers}")
    print(f"响应内容: {response.text}")
    return response

if __name__ == "__main__":
    data = {
        "deviceSn": "M014100932303000372",
        "deviceId": "7",  # 改为字符串
        "deviceName": "测试2",
        "timestamp": str(int(time.time() * 1000)),  # 改为字符串
        "captureTime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "personName": "程伟源",
        "personUuid": "2013523986664849409",
        "faceScore": "85.4124",
        "faceImagePath": "./faces_with_recognition/网络摄像头_face_2_20260120_170354_437079.jpg"
    }
    post_form("http://192.168.21.47:10102/http_alarm_push", data)
