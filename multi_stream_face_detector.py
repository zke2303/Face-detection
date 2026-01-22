# -*- coding: utf-8 -*-
'''
多路视频流人脸检测与保存工具

该工具支持同时从多个视频源（如摄像头、视频文件、网络流）中检测人脸，
并将检测到的人脸图像保存到指定目录中。

主要功能：
- 支持多个视频流同时处理（摄像头、视频文件、网络流）
- 实时人脸检测与图像保存
- 自动创建输出目录
- 多线程处理提高效率
- 断流自动重连机制
- 统计信息显示
- 支持CPU和GPU加速
- 支持多种硬件加速后端
'''

import cv2
import os
import time
from datetime import datetime
import threading
import queue

def auto_detect_dnn_backend_target():
    """
    自动探测可用的DNN后端和目标设备
    """
    available_backends = []
    available_targets = []
    
    # 测试可用的后端
    backends_to_test = [
        (cv2.dnn.DNN_BACKEND_DEFAULT, "DEFAULT"),
        (cv2.dnn.DNN_BACKEND_OPENCV, "OPENCV"),
        (cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE, "INFERENCE_ENGINE"),
        (cv2.dnn.DNN_BACKEND_VKCOM, "VKCOM"),
        (cv2.dnn.DNN_BACKEND_CUDA, "CUDA")
    ]
    
    # 测试可用的目标设备
    targets_to_test = [
        (cv2.dnn.DNN_TARGET_CPU, "CPU"),
        (cv2.dnn.DNN_TARGET_OPENCL, "OPENCL"),
        (cv2.dnn.DNN_TARGET_OPENCL_FP16, "OPENCL_FP16"),
        (cv2.dnn.DNN_TARGET_VULKAN, "VULKAN"),
        (cv2.dnn.DNN_TARGET_CUDA, "CUDA"),
        (cv2.dnn.DNN_TARGET_CUDA_FP16, "CUDA_FP16")
    ]
    
    # 创建一个简单的网络用于测试
    try:
        # 创建一个小的测试网络
        test_net = cv2.dnn.readNetFromTensorflow(
            'models/opencv_face_detector_uint8.pb',
            'models/opencv_face_detector.pbtxt'
        )
        
        print("检测可用的DNN后端和目标设备:")
        
        # 测试各个后端
        for backend, backend_name in backends_to_test:
            try:
                test_net.setPreferableBackend(backend)
                available_backends.append((backend, backend_name))
                print(f"  后端 {backend_name}: 可用")
            except Exception as e:
                print(f"  后端 {backend_name}: 不可用 ({str(e)})")
        
        # 测试各个目标设备
        for target, target_name in targets_to_test:
            try:
                test_net.setPreferableTarget(target)
                available_targets.append((target, target_name))
                print(f"  目标 {target_name}: 可用")
            except Exception as e:
                print(f"  目标 {target_name}: 不可用 ({str(e)})")
                
    except Exception as e:
        print(f"无法加载测试网络: {e}")
        # 如果无法加载模型，则简单地列出所有可能的选项
        print("可能的后端和目标设备:")
        for _, backend_name in backends_to_test:
            print(f"  后端: {backend_name}")
        for _, target_name in targets_to_test:
            print(f"  目标: {target_name}")
    
    # 选择最优的后端和目标
    best_backend = cv2.dnn.DNN_BACKEND_DEFAULT
    best_target = cv2.dnn.DNN_TARGET_CPU
    
    # 优先选择高性能组合
    if (cv2.dnn.DNN_BACKEND_CUDA, "CUDA") in available_backends:
        best_backend = cv2.dnn.DNN_BACKEND_CUDA
        if (cv2.dnn.DNN_TARGET_CUDA_FP16, "CUDA_FP16") in available_targets:
            best_target = cv2.dnn.DNN_TARGET_CUDA_FP16
        elif (cv2.dnn.DNN_TARGET_CUDA, "CUDA") in available_targets:
            best_target = cv2.dnn.DNN_TARGET_CUDA
    elif (cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE, "INFERENCE_ENGINE") in available_backends:
        best_backend = cv2.dnn.DNN_BACKEND_INFERENCE_ENGINE
        if (cv2.dnn.DNN_TARGET_OPENCL_FP16, "OPENCL_FP16") in available_targets:
            best_target = cv2.dnn.DNN_TARGET_OPENCL_FP16
        elif (cv2.dnn.DNN_TARGET_OPENCL, "OPENCL") in available_targets:
            best_target = cv2.dnn.DNN_TARGET_OPENCL
        else:
            best_target = cv2.dnn.DNN_TARGET_CPU
    elif (cv2.dnn.DNN_BACKEND_OPENCV, "OPENCV") in available_backends:
        best_backend = cv2.dnn.DNN_BACKEND_OPENCV
        if (cv2.dnn.DNN_TARGET_OPENCL_FP16, "OPENCL_FP16") in available_targets:
            best_target = cv2.dnn.DNN_TARGET_OPENCL_FP16
        elif (cv2.dnn.DNN_TARGET_OPENCL, "OPENCL") in available_targets:
            best_target = cv2.dnn.DNN_TARGET_OPENCL
        else:
            best_target = cv2.dnn.DNN_TARGET_CPU
    
    print(f"\n推荐配置:")
    print(f"  最佳后端: {[name for be, name in available_backends if be == best_backend][0] if any(be == best_backend for be, _ in available_backends) else 'DEFAULT'}")
    print(f"  最佳目标: {[name for tg, name in available_targets if tg == best_target][0] if any(tg == best_target for tg, _ in available_targets) else 'CPU'}")
    
    return best_backend, best_target


class MultiStreamFaceDetector:
    """
    多路视频流人脸检测器类
    
    该类负责管理多个视频流，对每个视频流进行人脸检测，
    并将检测到的人脸图像保存到指定目录。
    """
    
    # 定义人脸区域向外扩展的像素数
    FACE_EXPAND_PIXELS = 30
    
    def __init__(self, output_dir="detected_faces", use_dnn=False):
        """
        初始化多路视频流人脸检测器

        Args:
            output_dir (str): 保存检测到的人脸图像的目录路径
            use_gpu (bool): 是否尝试使用GPU加速
        """

        # 创建输出目录
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        self.use_dnn = use_dnn
        self.streams = {}
        self.is_running = False

        # 用于线程间通信的队列，存储检测到的人脸信息
        self.face_queue = queue.Queue()

        self.detector_type = {}
        self.detector_dnn_net = {}
        self.detector_haar = {}

    def init_face_detector(self, stream_id, use_dnn):
        """
        初始化人脸检测器，支持CPU/GPU

        Args:
            stream_id (int): 流ID
            use_gpu (bool): 是否尝试使用GPU加速
        """

        if use_dnn:
            # 自动探测最佳后端和目标
            # dnn_backend = cv2.dnn.DNN_BACKEND_DEFAULT
            # dnn_target = cv2.dnn.DNN_TARGET_CPU

            # windows 11 + Iris Xe 显卡
            dnn_backend = cv2.dnn.DNN_BACKEND_VKCOM
            dnn_target = cv2.dnn.DNN_TARGET_VULKAN

            # dnn_backend, dnn_target = auto_detect_dnn_backend_target()
            # auto_detect_dnn_backend_target()

            net = cv2.dnn.readNetFromTensorflow(
                'dnn_models/opencv_face_detector_uint8.pb',
                'dnn_models/opencv_face_detector.pbtxt')
            net.setPreferableBackend(dnn_backend)
            net.setPreferableTarget(dnn_target)
            self.detector_type[stream_id] = 'dnn'
            self.detector_dnn_net[stream_id] = net

            if dnn_target == cv2.dnn.DNN_TARGET_CPU:
                print("使用CPU加速的DNN人脸检测器")
            else:
                print("使用GPU加速的DNN人脸检测器")
        else:
            # 使用Haar级联分类器进行人脸检测（CPU）
            self.detector_haar[stream_id] = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.detector_type[stream_id] = 'haar'
            print("使用CPU的Haar级联分类器")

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

        # 存储视频流信息
        self.streams[stream_id] = {
            'cap': cap,
            'name': stream_name,
            'source': source,
            'backend': backend,
            'frame_count': 0,
            'face_count': 0
        }
        print(f"已添加视频流: {stream_name} (ID: {stream_id}, 后端: {backend})")

        return True

    def detect_faces_dnn(self, stream_id, frame):
        """
        使用DNN进行人脸检测（支持GPU）

        Args:
            frame (numpy.ndarray): 输入图像帧

        Returns:
            list: 检测到的人脸边界框列表 [(x, y, w, h), ...]
        """

        height, width = frame.shape[:2]

        # 创建图像blob用于DNN输入
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123])

        self.detector_dnn_net[stream_id].setInput(blob)
        detections = self.detector_dnn_net[stream_id].forward()

        faces = []
        # 遍历所有检测结果
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            # 只保留置信度大于0.5的检测结果
            if confidence > 0.5:
                x1 = int(detections[0, 0, i, 3] * width)
                y1 = int(detections[0, 0, i, 4] * height)
                x2 = int(detections[0, 0, i, 5] * width)
                y2 = int(detections[0, 0, i, 6] * height)
                faces.append((x1, y1, x2-x1, y2-y1))

        return faces

    def detect_faces_haar(self, stream_id, frame):
        """
        使用Haar级联分类器进行人脸检测

        Args:
            frame (numpy.ndarray): 输入图像帧

        Returns:
            list: 检测到的人脸边界框列表 [(x, y, w, h), ...]
        """

        # 转换为灰度图像以提高检测效率
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # 使用Haar级联分类器检测人脸
        faces = self.detector_haar[stream_id].detectMultiScale(
            gray,
            scaleFactor=1.1,      # 图像缩放比例
            minNeighbors=5,       # 每个人脸候选矩形应保留的邻居数
            minSize=(50, 50)      # 检测人脸的最小尺寸
        )
        return faces

    def detect_faces(self, stream_id, frame):
        """
        人脸检测统一接口

        Args:
            frame (numpy.ndarray): 输入图像帧

        Returns:
            list: 检测到的人脸边界框列表
        """

        if self.detector_type[stream_id] == 'dnn':
            return self.detect_faces_dnn(stream_id, frame)
        else:
            return self.detect_faces_haar(stream_id, frame)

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

        # 调整图像大小以便保存
        height, width = face_img.shape[:2]
        max_dim = 500
        if height > max_dim or width > max_dim:
            scale = max_dim / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            face_img = cv2.resize(face_img, (new_width, new_height))

        # 保存图像
        # cv2.imwrite(filepath, face_img)
        return filepath

    def process_stream(self, stream_id):
        """
        处理单个视频流
        
        Args:
            stream_id (int/str): 视频流标识符
        """

        stream_info = self.streams[stream_id]
        cap = stream_info['cap']

        self.init_face_detector(stream_id, self.use_dnn)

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

            # 每5帧检测一次人脸以提高性能
            if stream_info['frame_count'] % 5 == 0:
                faces = self.detect_faces(stream_id, frame)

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
                        'timestamp': datetime.now()
                    })

                    # 在帧上绘制矩形框（可选，用于显示）
                    #cv2.rectangle(frame, (x_expanded, y_expanded),
                    #              (x_expanded+w_expanded, y_expanded+h_expanded), 
                    #              (0, 255, 0), 2)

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
        print(f"视频流 {stream_info['name']} 处理结束")

    def start_detection(self):
        """
        开始检测所有视频流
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

        # 主线程处理保存的人脸信息
        try:
            while self.is_running:
                try:
                    # 从队列中获取人脸信息
                    face_info = self.face_queue.get(timeout=1)
                    print(f"检测到人脸 - 流: {face_info['stream_name']}, 保存路径: {face_info['filepath']}")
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

    def get_statistics(self):
        """
        获取统计信息

        Returns:
            dict: 各视频流的统计信息和总人脸数
        """

        stats = {}
        total_faces = 0
        for stream_id, info in self.streams.items():
            stats[stream_id] = {
                'name': info['name'],
                'faces_detected': info['face_count']
            }
            total_faces += info['face_count']
        stats['total_faces'] = total_faces
        return stats


def main():
    """
    主函数
    """

    # 检查系统硬件支持
    print("\n===== 系统硬件支持检查 =====")
    print(f"OpenCV版本: {cv2.__version__}")
    print("可用的后端:")
    backends = [
        ('CAP_FFMPEG', cv2.CAP_FFMPEG),
        ('CAP_GSTREAMER', cv2.CAP_GSTREAMER),
        ('CAP_DSHOW', cv2.CAP_DSHOW),
    ]

    for name, backend in backends:
        try:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                print(f"  {name}: 支持")
                cap.release()
            else:
                print(f"  {name}: 不支持")
        except:
            print(f"  {name}: 错误")

    # CUDA检查
    try:
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            print("  CUDA: 支持")
        else:
            print("  CUDA: 不支持")
    except:
        print("  CUDA: 不支持")

    # 创建支持硬件加速的检测器
    detector = MultiStreamFaceDetector(
        output_dir="detected_faces",
        use_dnn=True  # 尝试使用DNN
    )

    # 添加视频流
    # 示例：本地摄像头、视频文件或网络流
    # detector.add_stream(0, 0, "本地摄像头")  # 0 表示默认摄像头
    # detector.add_stream(1, "https://wdl.wallstreetcn.com/41aae4d2-390a-48ff-9230-ee865552e72d", "视频文件1")
    # detector.add_stream(2, "rtsp://username:password@ip:port/stream", "网络摄像头")
    detector.add_stream(1, "rtsp://admin:tentcoo2025@192.168.21.51:554/Streaming/Channels/101", "网络摄像头")
    # detector.add_stream(0, "rtsp://127.0.0.1:8554/stream", "网络摄像头0")
    # detector.add_stream(1, "rtsp://127.0.0.1:8554/stream", "网络摄像头1")
    # detector.add_stream(2, "rtsp://127.0.0.1:8554/stream", "网络摄像头2")
    # detector.add_stream(3, "rtsp://127.0.0.1:8554/stream", "网络摄像头3")
    # detector.add_stream(4, "rtsp://127.0.0.1:8554/stream", "网络摄像头4")
    # detector.add_stream(5, "rtsp://127.0.0.1:8554/stream", "网络摄像头5")
    # detector.add_stream(6, "rtsp://127.0.0.1:8554/stream", "网络摄像头6")
    # detector.add_stream(7, "rtsp://127.0.0.1:8554/stream", "网络摄像头7")
    # detector.add_stream(8, "rtsp://127.0.0.1:8554/stream", "网络摄像头8")
    # detector.add_stream(9, "rtsp://127.0.0.1:8554/stream", "网络摄像头9")
    
    # # 如果没有添加任何流，使用默认摄像头
    # if not detector.streams:
    #     print("未添加视频流，使用默认摄像头")
    #     detector.add_stream(0, 0, "默认摄像头")
    
    # # 如果支持CUDA，尝试使用CUDA后端
    # try:
    #     detector.add_stream(1, 0, "本地摄像头_CUDA", backend='cuda')
    # except Exception as e:
    #     print(f"CUDA后端不可用: {e}")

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
            if stream_id != 'total_faces':
                print(f"{info['name']}: 检测到 {info['faces_detected']} 张人脸")
        print(f"总共检测到: {stats['total_faces']} 张人脸")


if __name__ == "__main__":
    main()
