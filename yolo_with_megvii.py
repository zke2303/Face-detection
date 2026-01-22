"""
YOLO人脸检测 + 旷视鸿图人脸识别 集成版（多线程多设备版）

该脚本将YOLOv8人脸检测与旷视鸿图分析盒人脸识别功能结合：
1. 使用YOLOv8检测视频流中的人脸
2. 多线程并发将检测到的人脸发送给多台旷视设备进行识别
3. 实时输出识别结果并保存到CSV
"""

import cv2
import os
import pandas as pd
import threading
import requests
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from pathlib import Path
from yolo8_rtsp import MultiStreamFaceDetectorYOLO
from megvii_megcube_face_recognizer import MegviiMegcubeFaceRecognizer


class AlarmPusher:
    """
    告警推送客户端
    
    用于向服务器推送人脸识别告警信息，支持 multipart/form-data 格式上传。
    """
    
    def __init__(self, server_url: str, device_sn: str, device_id: int, device_name: str, verbose: bool = False):
        """
        初始化告警推送客户端
        
        参数：
            server_url: 服务器地址，例如 "http://192.168.21.47:10102/http_alarm_push"
            device_sn: 设备序列号
            device_id: 设备ID
            device_name: 设备名称
            verbose: 是否打印详细日志，默认为 False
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
    ) -> Optional[requests.Response]:
        """
        推送告警信息到服务器
        
        参数：
            person_uuid: 人员UUID
            person_name: 人员姓名
            face_score: 人脸评分
            face_image_path: 人脸图片路径（小图）
            background_image_path: 背景图片路径（大图，可选）
            
        返回：
            requests.Response 对象，失败返回 None
        """
        # 验证文件是否存在
        face_path = Path(face_image_path)
        if not face_path.exists():
            self._log(f"人脸图片不存在: {face_image_path}")
            return None
        
        if background_image_path:
            bg_path = Path(background_image_path)
            if not bg_path.exists():
                self._log(f"背景图片不存在: {background_image_path}")
                background_image_path = None
        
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
            self._log("  → 推送告警信息...")
            self._log(f"     设备SN: {data['sn']}")
            self._log(f"     人员: {person_name} ({person_uuid})")
            self._log(f"     人脸评分: {face_score}")
            
            # 发送请求
            response = requests.post(self.server_url, data=data, files=files, timeout=5)
            
            # 打印响应信息
            self._log(f"     状态码: {response.status_code}")
            
            # 检查响应状态
            response.raise_for_status()
            
            return response
            
        except Exception as e:
            self._log(f"  ! 告警推送失败: {e}")
            return None
        finally:
            # 确保关闭所有文件
            for _, file in files:
                try:
                    file.close()
                except:
                    pass

@dataclass
class MegviiConfig:
    """旷视设备连接配置"""
    device_ip: str
    device_port: str = "80"
    username: str = "admin"
    password: str = ""
    device_name: str = ""  # 设备名称，用于区分多台设备
    
    def __post_init__(self):
        if not self.device_name:
            self.device_name = f"旷视设备_{self.device_ip}"
    
    def to_dict(self) -> dict:
        return {
            "DEVICE_IP": self.device_ip,
            "DEVICE_PORT": self.device_port,
            "USERNAME": self.username,
            "PASSWORD": self.password
        }


@dataclass
class YOLOConfig:
    """YOLO检测配置"""
    model_path: str = "yolov8n-face-lindevs.pt"
    device: Optional[str] = None  # None = 自动选择
    conf_threshold: float = 0.7   # 检测置信度阈值
    frontal_only: bool = True     # 只检测正脸
    frontal_threshold: float = 0.5  # 正脸判断阈值


@dataclass
class StreamConfig:
    """视频流配置"""
    stream_id: int
    source: str  # RTSP地址、视频文件路径或摄像头索引
    name: str = ""
    backend: Optional[str] = None  # 硬件加速后端
    
    def __post_init__(self):
        if not self.name:
            self.name = f"stream_{self.stream_id}"


@dataclass
class AlarmConfig:
    """告警推送配置"""
    enabled: bool = False  # 是否启用告警推送
    server_url: str = ""  # 告警服务器地址
    device_sn: str = ""  # 设备序列号
    device_id: int = 0  # 设备ID
    device_name: str = ""  # 设备名称
    verbose: bool = False  # 是否打印详细日志


@dataclass
class DetectorConfig:
    """检测器总配置"""
    megvii_devices: List[MegviiConfig]  # 支持多台旷视设备
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    streams: List[StreamConfig] = field(default_factory=list)
    output_dir: str = "faces_with_recognition"
    csv_output: str = "recognition_results.csv"
    recognition_threshold: float = 0.6  # 旷视识别置信度阈值
    max_workers: int = 4  # 识别线程池大小
    alarm: Optional[AlarmConfig] = None  # 告警推送配置


class MegviiDeviceManager:
    """
    旷视设备管理器 - 管理多台旷视设备的连接和识别
    """
    
    def __init__(self, device_configs: List[MegviiConfig]):
        """
        初始化设备管理器
        
        Args:
            device_configs: 多台旷视设备的配置列表
        """
        self.devices: Dict[str, MegviiMegcubeFaceRecognizer] = {}
        self.device_configs = device_configs
        self._lock = threading.Lock()
        
        # 初始化所有设备
        self._init_devices()
    
    def _init_devices(self):
        """初始化所有旷视设备"""
        for config in self.device_configs:
            try:
                recognizer = MegviiMegcubeFaceRecognizer(config.to_dict())
                self.devices[config.device_name] = recognizer
                print(f"  ✓ {config.device_name} ({config.device_ip}) 连接成功")
            except Exception as e:
                print(f"  ✗ {config.device_name} ({config.device_ip}) 连接失败: {e}")
    
    def recognize_on_device(self, device_name: str, face_img, confidence_threshold: float):
        """
        在指定设备上进行人脸识别
        
        Args:
            device_name: 设备名称
            face_img: 人脸图像
            confidence_threshold: 置信度阈值
        
        Returns:
            tuple: (设备名称, 识别结果)
        """
        recognizer = self.devices.get(device_name)
        if not recognizer:
            return device_name, None
        
        try:
            result = recognizer.recognize_faces(
                frame=face_img,
                confidence_threshold=confidence_threshold
            )
            return device_name, result
        except Exception as e:
            print(f"  ! {device_name} 识别错误: {e}")
            return device_name, None
    
    def recognize_on_all_devices(self, face_img, confidence_threshold: float, max_workers: int = 4):
        """
        在所有设备上并发进行人脸识别
        
        Args:
            face_img: 人脸图像
            confidence_threshold: 置信度阈值
            max_workers: 线程池大小
        
        Returns:
            list: [(设备名称, 识别结果), ...]
        """
        results = []
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.recognize_on_device, 
                    device_name, 
                    face_img, 
                    confidence_threshold
                ): device_name
                for device_name in self.devices.keys()
            }
            
            for future in as_completed(futures):
                device_name, result = future.result()
                results.append((device_name, result))
        
        return results
    
    def logout_all(self):
        """登出所有设备"""
        for device_name, recognizer in self.devices.items():
            try:
                recognizer.logout()
                print(f"  ✓ {device_name} 已登出")
            except Exception as e:
                print(f"  ✗ {device_name} 登出失败: {e}")
    
    @property
    def device_count(self) -> int:
        return len(self.devices)
    
    @property
    def device_names(self) -> List[str]:
        return list(self.devices.keys())


class YOLOWithMegviiRecognizer(MultiStreamFaceDetectorYOLO):
    """
    YOLO检测 + 旷视识别 集成检测器（多线程多设备版）
    
    继承自MultiStreamFaceDetectorYOLO，在检测到人脸后自动调用多台旷视设备进行识别
    """
    
    def __init__(self, config: DetectorConfig):
        """
        初始化集成识别器
        
        Args:
            config (DetectorConfig): 检测器配置对象
        """
        self.config = config
        
        # 初始化YOLO检测器
        super().__init__(
            output_dir=config.output_dir,
            model_path=config.yolo.model_path,
            device=config.yolo.device,
            conf_threshold=config.yolo.conf_threshold,
            frontal_only=config.yolo.frontal_only,
            frontal_threshold=config.yolo.frontal_threshold
        )
        
        # 初始化旷视设备管理器
        print("\n正在连接旷视设备...")
        self.device_manager = MegviiDeviceManager(config.megvii_devices)
        self.recognition_enabled = self.device_manager.device_count > 0
        
        if self.recognition_enabled:
            print(f"已连接 {self.device_manager.device_count} 台旷视设备")
        else:
            print("没有可用的旷视设备，将继续运行但不进行识别")
        
        # 初始化告警推送器
        self.alarm_pusher = None
        if config.alarm and config.alarm.enabled:
            self.alarm_pusher = AlarmPusher(
                server_url=config.alarm.server_url,
                device_sn=config.alarm.device_sn,
                device_id=config.alarm.device_id,
                device_name=config.alarm.device_name,
                verbose=config.alarm.verbose
            )
            print(f"已启用告警推送: {config.alarm.server_url}")
        
        # 统计信息
        self.recognized_count = 0
        self.unrecognized_count = 0
        self.alarm_pushed_count = 0  # 告警推送成功计数
        
        # 识别记录列表（线程安全）
        self.recognition_records: List[Dict[str, Any]] = []
        self._records_lock = threading.Lock()
    
    def add_streams_from_config(self):
        """从配置中添加所有视频流"""
        for stream in self.config.streams:
            self.add_stream(
                stream_id=stream.stream_id,
                source=stream.source,
                stream_name=stream.name,
                backend=stream.backend
            )
    
    def save_face(self, face_img, stream_id, face_index, original_frame=None):
        """
        重写父类保存方法，增加多设备并发识别逻辑和原始帧保存
        
        Args:
            face_img (numpy.ndarray): 人脸图像
            stream_id (int/str): 视频流标识符
            face_index (int): 人脸索引
            original_frame (numpy.ndarray): 原始完整帧（可选）
        
        Returns:
            str: 保存的文件路径
        """
        # 保存人脸图片
        filepath = super().save_face(face_img, stream_id, face_index)
        
        # 保存原始完整帧作为背景图
        background_path = None
        if original_frame is not None:
            stream_name = self.streams[stream_id]['name']
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            bg_filename = f"{stream_name}_background_{face_index}_{timestamp}.jpg"
            background_path = os.path.join(self.config.output_dir, bg_filename)
            cv2.imwrite(background_path, original_frame)
        
        # 多设备并发识别
        if self.recognition_enabled:
            self._recognize_on_all_devices(face_img, filepath, stream_id, background_path)
        
        return filepath
    
    def _recognize_on_all_devices(self, face_img, filepath: str, stream_id, background_path: Optional[str] = None):
        """
        在所有旷视设备上并发识别人脸
        
        Args:
            face_img: 人脸图像
            filepath: 保存的人脸图片路径
            stream_id: 视频流ID
            background_path: 原始帧背景图路径（可选）
        """
        print(f"  → 正在 {self.device_manager.device_count} 台设备上并发识别...")
        
        results = self.device_manager.recognize_on_all_devices(
            face_img=face_img,
            confidence_threshold=self.config.recognition_threshold,
            max_workers=self.config.max_workers
        )
        
        # 处理所有设备的识别结果
        any_recognized = False
        for device_name, result in results:
            if result:
                any_recognized = True
                self._handle_recognized(result, filepath, stream_id, device_name, background_path)
        
        if not any_recognized:
            self._handle_unrecognized()
    
    def _handle_recognized(self, result, filepath: str, stream_id, device_name: str, background_path: Optional[str] = None):
        """处理识别成功的情况"""
        with self._records_lock:
            self.recognized_count += 1
        
        print(f"  ✓ [{device_name}] 识别成功: {result.person_name} "
              f"(组: {result.group_name}, "
              f"ID: {result.person_id}, "
              f"置信度: {result.confidence_threshold:.2f})")
        
        # 推送告警
        if self.alarm_pusher:
            try:
                response = self.alarm_pusher.push_alarm(
                    person_uuid=str(result.person_id),
                    person_name=result.person_name,
                    face_score=80,
                    face_image_path=filepath,
                    background_image_path=background_path  # 使用原始帧作为背景图
                )
                if response and response.status_code == 200:
                    with self._records_lock:
                        self.alarm_pushed_count += 1
                    print(f"  ✓ 告警推送成功")
            except Exception as e:
                print(f"  ! 告警推送异常: {e}")
        
        # 线程安全地记录
        record = {
            '时间': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            '识别设备': device_name,
            '人员姓名': result.person_name,
            '人员ID': result.person_id,
            '所属组': result.group_name,
            '组ID': result.group_id,
            '置信度': result.confidence_threshold,
            '图片路径': filepath,
            '视频流': self.streams[stream_id]['name']
        }
        
        with self._records_lock:
            self.recognition_records.append(record)
    
    def _handle_unrecognized(self):
        """处理所有设备都未识别的情况"""
        with self._records_lock:
            self.unrecognized_count += 1
        print(f"  ✗ 所有设备均未识别到已注册人员")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            dict: 包含检测和识别统计信息
        """
        stats = super().get_statistics()
        
        if self.recognition_enabled:
            with self._records_lock:
                stats['recognized_faces'] = self.recognized_count
                stats['unrecognized_faces'] = self.unrecognized_count
                stats['devices_used'] = self.device_manager.device_names
                if self.alarm_pusher:
                    stats['alarm_pushed'] = self.alarm_pushed_count
        
        return stats
    
    def save_recognition_results_to_csv(self, output_file: Optional[str] = None):
        """
        将识别记录保存为CSV文件
        
        Args:
            output_file (str): CSV文件路径，默认使用配置中的路径
        """
        output_file = output_file or self.config.csv_output
        
        with self._records_lock:
            if not self.recognition_records:
                print("没有识别记录需要保存")
                return
            
            records_to_save = self.recognition_records.copy()
        
        try:
            df = pd.DataFrame(records_to_save)
            
            # 追加模式
            if os.path.exists(output_file):
                existing_df = pd.read_csv(output_file)
                df = pd.concat([existing_df, df], ignore_index=True)
            
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"\n识别记录已保存到: {output_file}")
            print(f"本次保存 {len(records_to_save)} 条记录")
            
        except Exception as e:
            print(f"保存CSV时发生错误: {e}")
    
    def stop_detection(self):
        """停止检测并清理资源"""
        super().stop_detection()
        
        # 保存识别记录
        self.save_recognition_results_to_csv()
        
        # 登出所有旷视设备
        print("\n正在登出旷视设备...")
        self.device_manager.logout_all()
    
    def print_statistics(self):
        """打印统计信息"""
        stats = self.get_statistics()
        
        print("\n===== 运行统计 =====")
        
        # 设备信息
        if 'devices_used' in stats:
            print(f"使用设备: {', '.join(stats['devices_used'])}")
        
        # 视频流统计
        for stream_id, info in stats.items():
            if isinstance(info, dict) and 'name' in info:
                print(f"\n{info['name']}:")
                print(f"  保存人脸: {info['faces_detected']} 张")
                print(f"  过滤侧脸: {info.get('faces_filtered', 0)} 张")
        
        print(f"\n总计:")
        print(f"  保存正脸: {stats['total_faces']} 张")
        print(f"  过滤侧脸: {stats.get('total_filtered', 0)} 张")
        
        if 'recognized_faces' in stats:
            print(f"  识别成功: {stats['recognized_faces']} 人次")
            print(f"  未识别: {stats['unrecognized_faces']} 人次")
            if 'alarm_pushed' in stats:
                print(f"  告警推送: {stats['alarm_pushed']} 次")
    
    def process_stream(self, stream_id):
        """
        重写父类的process_stream方法，在调用save_face时传递原始帧
        
        Args:
            stream_id (int/str): 视频流标识符
        """
        import time
        import queue as q
        
        stream_info = self.streams[stream_id]
        cap = stream_info['cap']

        while self.is_running:
            # 读取视频帧
            ret, frame = cap.read()
            if not ret:
                print(f"视频流 {stream_info['name']} 读取失败，尝试重新连接...")
                time.sleep(2)

                # 尝试重新连接
                cap.release()
                cap = cv2.VideoCapture(stream_info['source'])
                if cap.isOpened():
                    stream_info['cap'] = cap
                    print(f"视频流 {stream_info['name']} 重新连接成功")
                else:
                    print(f"视频流 {stream_info['name']} 重新连接失败")
                continue

            stream_info['frame_count'] += 1

            # 根据系统时间控制检测间隔，实现每秒检测一次
            current_time = time.time()
            if current_time - stream_info.get('last_detect_time', 0) >= 1.0:
                # 第一次检测时启用调试信息
                debug = (stream_info.get('last_detect_time', 0) == 0)
                stream_info['last_detect_time'] = current_time
                faces, total_detected, filtered_count = self.detect_faces(
                    frame, 
                    conf_threshold=self.conf_threshold,
                    debug=debug
                )
                
                # 累计被过滤的人脸数量
                stream_info['filtered_face_count'] += filtered_count

                for i, (x, y, w, h) in enumerate(faces):
                    # 扩大人脸区域指定像素数
                    expand_pixels = self.FACE_EXPAND_PIXELS
                    x_expanded = max(0, x - expand_pixels)
                    y_expanded = max(0, y - expand_pixels)
                    w_expanded = min(frame.shape[1] - x_expanded, w + 2 * expand_pixels)
                    h_expanded = min(frame.shape[0] - y_expanded, h + 2 * expand_pixels)
                    
                    # 提取扩大后的人脸区域
                    face_img = frame[y_expanded:y_expanded+h_expanded, x_expanded:x_expanded+w_expanded]

                    # 保存人脸图片（传递原始帧）
                    filepath = self.save_face(face_img, stream_id, i, original_frame=frame)
                    stream_info['face_count'] += 1

                    # 将信息放入队列供主线程处理
                    self.face_queue.put({
                        'stream_id': stream_id,
                        'stream_name': stream_info['name'],
                        'filepath': filepath,
                        'timestamp': datetime.now(),
                        'bbox': (x, y, w, h)
                    })

            # 添加短暂延迟以减少CPU使用率
            time.sleep(0.03)

        cap.release()
        cv2.destroyAllWindows()
        print(f"视频流 {stream_info['name']} 处理结束")

    
    def run(self):
        """运行检测器（主入口）"""
        # 添加视频流
        self.add_streams_from_config()
        
        if not self.streams:
            print("未配置任何视频流，程序退出")
            return
        
        try:
            print("\n开始检测（按 Ctrl+C 停止）...\n")
            self.start_detection()
        except KeyboardInterrupt:
            print("\n\n接收到中断信号，正在停止...")
        except Exception as e:
            print(f"\n发生错误: {e}")
        finally:
            self.stop_detection()
            self.print_statistics()


def create_default_config() -> DetectorConfig:
    """
    创建默认配置（示例）
    
    Returns:
        DetectorConfig: 配置对象
    """
    return DetectorConfig(
        # 多台旷视设备配置
        megvii_devices=[
            MegviiConfig(
                device_ip="192.168.21.58",
                device_port="80",
                username="admin",
                password="Admin@123",
                device_name="旷视设备1"
            ),
            # 添加更多设备
            # MegviiConfig(
            #     device_ip="192.168.21.59",
            #     device_port="80",
            #     username="admin",
            #     password="Admin@123",
            #     device_name="旷视设备2"
            # ),
        ],
        # YOLO检测配置
        yolo=YOLOConfig(
            model_path="yolov8n-face-lindevs.pt",
            device=None,
            conf_threshold=0.7,
            frontal_only=True,
            frontal_threshold=0.5
        ),
        # 视频流配置
        streams=[
            StreamConfig(
                stream_id=1,
                source="rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101",
                name="网络摄像头"
            ),
            # StreamConfig(
            #     stream_id=2,
            #     source=0,
            #     name="本地摄像头"
            # ),
        ],
        # 其他配置
        output_dir="faces_with_recognition",
        csv_output="recognition_results.csv",
        recognition_threshold=0.6,
        max_workers=4,  # 识别线程池大小
        # 告警推送配置（可选）
        alarm=AlarmConfig(
            enabled=True,  # 启用告警推送
            server_url="http://192.168.18.159:10102/http_alarm_push",
            device_sn="M014100932303000372",
            device_id=7,
            device_name="测试2",
            verbose=False  # 设为 True 可查看详细日志
        )
    )


def main():
    """主函数"""
    print("\n===== YOLO + 旷视人脸识别集成系统（多设备版） =====")
    
    # 创建配置
    config = create_default_config()
    
    # 创建并运行检测器
    detector = YOLOWithMegviiRecognizer(config)
    detector.run()


if __name__ == "__main__":
    main()
