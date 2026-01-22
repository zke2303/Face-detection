"""
多路视频流人脸检测与保存工具 (YOLOv8版)

该工具支持同时从多个视频源（如摄像头、视频文件、网络流）中检测人脸，
使用YOLOv8模型进行检测,并将检测到的人脸图像保存到指定目录中。

主要功能：
- 支持多个视频流同时处理（摄像头、视频文件、网络流）
- 实时人脸检测与图像保存
- 自动创建输出目录
- 多线程处理提高效率
- 断流自动重连机制
- 统计信息显示
- 支持CPU和GPU加速
"""

import cv2
import os
import time
from datetime import datetime
import threading
import queue
from ultralytics import YOLO


def check_yolo_device():
    """
    检查YOLOv8可用设备
    """
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"YOLOv8将使用设备: {device}")
    if device == 'cuda':
        print(f"CUDA设备数量: {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            print(f"CUDA当前设备: {torch.cuda.current_device()}")
            print(f"GPU名称: {torch.cuda.get_device_name(torch.cuda.current_device())}")
    return device


class MultiStreamFaceDetectorYOLO:
    """
    多路视频流人脸检测器类 (YOLOv8版)
    
    该类负责管理多个视频流，使用YOLOv8模型对每个视频流进行人脸检测，
    并将检测到的人脸图像保存到指定目录。
    """
    
    # 定义人脸区域向外扩展的像素数
    FACE_EXPAND_PIXELS = 80
    
    def __init__(self, output_dir="detected_faces", model_path="yolov8n-face.pt", device=None, conf_threshold=0.5, frontal_only=True, frontal_threshold=0.3):
        """
        初始化多路视频流人脸检测器

        Args:
            output_dir (str): 保存检测到的人脸图像的目录路径
            model_path (str): YOLOv8模型路径
            device (str): 计算设备 ('cpu', 'cuda', 'mps'等)
            conf_threshold (float): 人脸检测置信度阈值，默认0.5
            frontal_only (bool): 是否只检测正脸，默认True
            frontal_threshold (float): 正脸判断阈值（两眼距离/脸宽的最小比例），默认0.3
        """

        # 创建输出目录
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 加载YOLOv8模型
        self.model = YOLO(model_path)
        self.device = device if device else check_yolo_device()
        self.model.to(self.device)
        
        # 设置置信度阈值
        self.conf_threshold = conf_threshold
        
        # 设置正脸检测参数
        self.frontal_only = frontal_only
        self.frontal_threshold = frontal_threshold
        
        print(f"YOLOv8人脸检测模型已加载，设备: {self.device}, 置信度阈值: {self.conf_threshold}")
        print(f"正脸过滤: {'启用' if frontal_only else '禁用'}, 正脸阈值: {frontal_threshold}")

        self.streams = {}
        self.is_running = False

        # 用于线程间通信的队列，存储检测到的人脸信息
        self.face_queue = queue.Queue()

    def set_hardware_acceleration(self, cap, backend=None):
        """
        设置视频解码硬件加速后端

        Args:
            cap (cv2.VideoCapture): 视频捕获对象
            backend (str): 硬件加速后端名称, 可选值：None, 'vaapi', 'dxva2', 'd3d11'

        Returns:
            cv2.VideoCapture: 配置后的视频捕获对象
        """

        # 尝试设置硬件加速后端
        try:
            if backend is None:
                # 自动选择可用的硬件加速后端，提供最大的兼容性
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
            elif backend == 'vaapi':
                # 使用VAAPI进行加速，用于Intel的GPU和集成显卡，常用于Linux系统
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_VAAPI)
            elif backend == 'dxva2':
                # 使用DXVA2进行加速，用于NVIDIA和AMD的显卡，常用于Windows系统
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_DXVA2)
            elif backend == 'd3d11':
                # 使用D3D11进行加速，常用于Windows系统
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11)
            else:
                # 无硬件加速
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE)
            print(f"已设置硬件加速后端: {backend}")
        except Exception as e:
            print(f"硬件加速设置失败: {e}")

        return cap

    def add_stream(self, stream_id, source, stream_name=None, backend=None):
        """
        添加视频流并设置硬件加速
        
        Args:
            stream_id (int/str): 视频流唯一标识符
            source (int/str): 视频源（摄像头索引、文件路径或网络流地址）
            stream_name (str): 视频流名称
            backend (str): 硬件加速后端，取值：None, 'vaapi', 'dxva2', 'd3d11'

        Returns:
            bool: 添加成功返回True，否则返回False
        """

        if stream_name is None:
            stream_name = f"stream_{stream_id}"

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"无法打开视频流: {source}")
            return False

        # 设置视频解码硬件加速
        cap = self.set_hardware_acceleration(cap, backend)

        # 获取视频流的FPS
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or fps is None:
            fps = 25  # 默认25fps
        print(f"视频流FPS: {fps}")

        # 存储视频流信息
        self.streams[stream_id] = {
            'cap': cap,
            'name': stream_name,
            'source': source,
            'backend': backend,
            'frame_count': 0,
            'face_count': 0,
            'filtered_face_count': 0,  # 被正脸过滤器拒绝的人脸数量
            'fps': fps,  # 存储FPS用于计算检测间隔
            'detect_interval': int(fps),  # 1秒检测1次 = 每fps帧检测一次
            'last_detect_time': 0  # 上次检测时间戳
        }
        print(f"已添加视频流: {stream_name} (ID: {stream_id}, 后端: {backend}, 检测间隔: {int(fps)}帧)")

        return True

    def is_frontal_face(self, bbox, keypoints, debug=False):
        """
        判断检测到的人脸是否为正脸（基于关键点）
        
        Args:
            bbox (tuple): 人脸边界框 (x, y, w, h)
            keypoints (list): 面部关键点坐标列表，格式为 [[x1,y1], [x2,y2], ...]
                             通常顺序为: 左眼、右眼、鼻子、左嘴角、右嘴角
            debug (bool): 是否输出调试信息
        
        Returns:
            bool: True表示正脸，False表示侧脸或其他角度
        """
        if keypoints is None or len(keypoints) < 2:
            # 如果没有关键点数据，使用宽高比作为备选方案
            x, y, w, h = bbox
            aspect_ratio = w / h if h > 0 else 0
            # 正脸通常宽高比在0.7-1.3之间
            is_frontal = 0.7 <= aspect_ratio <= 1.3
            if debug:
                print(f"  [备选方案] 使用宽高比判断: {aspect_ratio:.2f}, 结果: {'正脸' if is_frontal else '侧脸'}")
            return is_frontal
        
        # 提取左眼和右眼的坐标（假设前两个关键点是左眼和右眼）
        left_eye = keypoints[0]  # [x, y]
        right_eye = keypoints[1]  # [x, y]
        
        # 计算两眼之间的水平距离
        eye_distance = abs(right_eye[0] - left_eye[0])
        
        # 计算人脸宽度
        x, y, w, h = bbox
        face_width = w
        
        # 计算两眼距离占脸宽的比例
        if face_width > 0:
            eye_ratio = eye_distance / face_width
        else:
            return False
        
        # 如果两眼距离占脸宽比例大于阈值，认为是正脸
        # 正脸时两眼距离通常占脸宽的30%-60%
        # 侧脸时这个比例会明显降低
        is_frontal = eye_ratio >= self.frontal_threshold
        
        if debug:
            print(f"  [关键点检测] 两眼距离: {eye_distance:.1f}px, 脸宽: {face_width}px, 比例: {eye_ratio:.2f}, 阈值: {self.frontal_threshold}, 结果: {'正脸' if is_frontal else '侧脸'}")
        
        return is_frontal

    def detect_faces_yolo(self, frame, conf_threshold=0.5, debug=False):
        """
        使用YOLOv8进行人脸检测（支持关键点检测和正脸过滤）

        Args:
            frame (numpy.ndarray): 输入图像帧
            conf_threshold (float): 置信度阈值
            debug (bool): 是否输出调试信息

        Returns:
            tuple: (检测到的人脸列表, 总检测数, 被过滤数)
                  faces: [(x, y, w, h), ...]
                  total_detected: 总检测到的人脸数
                  filtered_count: 被正脸过滤器拒绝的数量
        """

        # 使用原图尺寸输入YOLO（向上取整为32的倍数，保持原图大小）
        h, w = frame.shape[:2]
        h_aligned = (h + 31) // 32 * 32
        w_aligned = (w + 31) // 32 * 32
        results = self.model(frame, verbose=False, device=self.device, conf=conf_threshold, imgsz=(h_aligned, w_aligned))
        
        faces = []
        total_detected = 0
        filtered_count = 0
        has_keypoints = False
        
        # 解析检测结果
        for result in results:
            boxes = result.boxes
            # 尝试获取关键点数据（如果模型支持）
            keypoints_data = result.keypoints if hasattr(result, 'keypoints') else None
            
            if boxes is not None:
                for idx, box in enumerate(boxes):
                    # 获取类别ID，只保留人脸类别（class_id == 0）
                    class_id = int(box.cls[0])
                    if class_id == 0:  # 仅保留人脸类别
                        total_detected += 1
                        
                        # 获取边界框坐标
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        x, y, w, h = int(x1), int(y1), int(x2-x1), int(y2-y1)
                        
                        # 提取当前人脸的关键点（如果可用）
                        keypoints = None
                        if keypoints_data is not None and keypoints_data.xy is not None:
                            try:
                                # keypoints.xy shape: [num_faces, num_keypoints, 2]
                                kpts = keypoints_data.xy[idx].cpu().numpy()
                                keypoints = kpts.tolist()  # 转换为列表格式
                                has_keypoints = True
                            except Exception as e:
                                # 关键点提取失败，继续使用None
                                pass
                        
                        # 如果启用了正脸过滤，进行正脸判断
                        if self.frontal_only:
                            if not self.is_frontal_face((x, y, w, h), keypoints, debug=debug):
                                filtered_count += 1
                                continue  # 跳过非正脸
                        
                        faces.append((x, y, w, h))
        
        # 输出关键点检测状态（仅第一次）
        if debug and total_detected > 0:
            print(f"关键点检测: {'成功' if has_keypoints else '失败(使用备选方案)'}")
        
        return faces, total_detected, filtered_count

    def detect_faces(self, frame, conf_threshold=0.5, debug=False):
        """
        人脸检测统一接口

        Args:
            frame (numpy.ndarray): 输入图像帧
            conf_threshold (float): 置信度阈值
            debug (bool): 是否输出调试信息

        Returns:
            tuple: (检测到的人脸列表, 总检测数, 被过滤数)
        """

        return self.detect_faces_yolo(frame, conf_threshold, debug=debug)

    def save_face(self, face_img, stream_id, face_index):
        """
        保存检测到的人脸图片

        Args:
            face_img (numpy.ndarray): 人脸图像
            stream_id (int/str): 视频流标识符
            face_index (int): 人脸索引

        Returns:
            str: 保存的文件路径
        """

        stream_name = self.streams[stream_id]['name']
        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        # 构造文件名
        filename = f"{stream_name}_face_{face_index}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)

        # 保存图像（保持原始尺寸）
        cv2.imwrite(filepath, face_img)
        return filepath

    def process_stream(self, stream_id):
        """
        处理单个视频流
        
        Args:
            stream_id (int/str): 视频流标识符
        """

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

                # 跳过当前帧, 如果失败会一直尝试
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

                    # 保存人脸图片
                    filepath = self.save_face(face_img, stream_id, i)
                    stream_info['face_count'] += 1

                    # 将信息放入队列供主线程处理
                    self.face_queue.put({
                        'stream_id': stream_id,
                        'stream_name': stream_info['name'],
                        'filepath': filepath,
                        'timestamp': datetime.now(),
                        'bbox': (x, y, w, h)
                    })

                    # 在帧上绘制矩形框（可选，用于显示）
                    # cv2.rectangle(frame, (x_expanded, y_expanded),
                    #               (x_expanded+w_expanded, y_expanded+h_expanded), 
                    #               (0, 255, 0), 2)

            # 检查帧是否为空
            if False and frame is not None and frame.size > 0:
                # 显示帧画面GUI窗口
                cv2.imshow(str(stream_id), frame)
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    self.is_running = False
                    break

            # 添加短暂延迟以减少CPU使用率
            time.sleep(0.03)

        cap.release()
        cv2.destroyAllWindows()
        print(f"视频流 {stream_info['name']} 处理结束")

    def start_detection(self, test_duration=None):
        """
        开始检测所有视频流
        
        Args:
            test_duration (float): 测试模式运行时长（秒），None表示持续运行
        """

        if not self.streams:
            print("没有可用的视频流")
            return

        self.is_running = True
        threads = []

        # 为每个视频流创建线程
        for stream_id in self.streams:
            thread = threading.Thread(target=self.process_stream, args=(stream_id,))
            thread.daemon = True  # 设置为守护线程
            thread.start()
            threads.append(thread)

        print(f"已启动 {len(threads)} 个视频流的人脸检测")
        if test_duration:
            print(f"测试模式: 将在 {test_duration} 秒后自动停止")

        # 记录开始时间
        start_time = time.time()

        # 主线程处理保存的人脸信息
        try:
            while self.is_running:
                # 检查是否超过测试时长
                if test_duration and (time.time() - start_time) >= test_duration:
                    print(f"\n测试时间已到({test_duration}秒)，自动停止检测...")
                    self.stop_detection()
                    break
                
                try:
                    # 从队列中获取人脸信息
                    face_info = self.face_queue.get(timeout=1)
                    print(f"检测到人脸 - 流: {face_info['stream_name']}, "
                          f"保存路径: {face_info['filepath']}, "
                          f"时间: {face_info['timestamp'].strftime('%H:%M:%S.%f')[:-3]}")
                except queue.Empty:
                    # 队列为空，继续循环
                    continue
        except KeyboardInterrupt:
            print("接收到中断信号，停止检测...")
            self.stop_detection()
        except Exception as e:
            print(f"检测过程中发生错误: {e}")
            self.stop_detection()

        # 等待所有线程结束
        for thread in threads:
            thread.join()

    def stop_detection(self):
        """
        停止检测
        """

        self.is_running = False
        cv2.destroyAllWindows()

    def get_statistics(self):
        """
        获取统计信息

        Returns:
            dict: 各视频流的统计信息和总人脸数
        """

        stats = {}
        total_faces = 0
        total_filtered = 0
        for stream_id, info in self.streams.items():
            stats[stream_id] = {
                'name': info['name'],
                'faces_detected': info['face_count'],
                'faces_filtered': info.get('filtered_face_count', 0)
            }
            total_faces += info['face_count']
            total_filtered += info.get('filtered_face_count', 0)
        stats['total_faces'] = total_faces
        stats['total_filtered'] = total_filtered
        return stats


def main():
    """
    主函数
    """

    # 检查系统硬件支持
    print("\n===== 系统硬件支持检查 =====")
    print(f"OpenCV版本: {cv2.__version__}")
    
    # 检查YOLOv8环境
    try:
        from ultralytics import YOLO
        print("YOLOv8库: 已安装")
    except ImportError:
        print("YOLOv8库: 未安装，请运行 'pip install ultralytics'")
        return
    
    # 创建使用YOLOv8的检测器
    detector = MultiStreamFaceDetectorYOLO(
        output_dir="detected_faces_yolo",
        model_path="yolov8n-face-lindevs.pt",  # 可替换为其他YOLOv8人脸模型
        device=None,  # 自动选择设备
        conf_threshold=0.5  # 人脸检测置信度阈值，值越高越严格（0.0-1.0）
    )

    # 添加视频流
    # 示例：本地摄像头、视频文件或网络流
    # detector.add_stream(0, 0, "本地摄像头")  # 0 表示默认摄像头
    # detector.add_stream(1, "path/to/video.mp4", "视频文件")
    # detector.add_stream(0, 0, "本地摄像头_0")  # 默认摄像头
    detector.add_stream(1, "rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101", "网络摄像头")
    
    # 如果没有添加任何流，使用默认摄像头
    if not detector.streams:
        print("未添加视频流，使用默认摄像头")
        detector.add_stream(0, 0, "默认摄像头")

    try:
        # 开始检测
        detector.start_detection()
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        # 显示统计信息
        stats = detector.get_statistics()
        print("\n===== 检测统计 =====")
        for stream_id, info in stats.items():
            if stream_id not in ['total_faces', 'total_filtered']:
                filtered = info.get('faces_filtered', 0)
                print(f"{info['name']}: 保存 {info['faces_detected']} 张正脸, 过滤 {filtered} 张侧脸/偏转人脸")
        print(f"总共保存: {stats['total_faces']} 张正脸")
        print(f"总共过滤: {stats.get('total_filtered', 0)} 张侧脸/偏转人脸")


if __name__ == "__main__":
    main()
