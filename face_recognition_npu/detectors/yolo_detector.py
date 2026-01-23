"""
多路视频流人脸检测器 (YOLOv8版 - PyTorch/CUDA)

该模块提供基于 YOLOv8 的人脸检测功能，支持多视频流并发处理。
"""

import cv2
import os
import time
from datetime import datetime
import threading
import queue
from ultralytics import YOLO
import torch


def check_yolo_device():
    """检查YOLOv8可用设备"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"YOLOv8将使用设备: {device}")
    if device == "cuda":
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

    FACE_EXPAND_PIXELS = 30

    def __init__(
        self,
        output_dir="detected_faces",
        model_path="yolov8n-face.pt",
        device=None,
        conf_threshold=0.5,
        frontal_only=True,
        frontal_threshold=0.3,
    ):
        """
        初始化多路视频流人脸检测器

        Args:
            output_dir (str): 保存检测到的人脸图像的目录路径
            model_path (str): YOLOv8模型路径
            device (str): 计算设备 ('cpu', 'cuda', 'mps'等)
            conf_threshold (float): 人脸检测置信度阈值
            frontal_only (bool): 是否只检测正脸
            frontal_threshold (float): 正脸判断阈值
        """
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        self.model = YOLO(model_path)
        self.device = device if device else check_yolo_device()
        self.model.to(self.device)

        self.conf_threshold = conf_threshold
        self.frontal_only = frontal_only
        self.frontal_threshold = frontal_threshold

        print(
            f"YOLOv8人脸检测模型已加载，设备: {self.device}, Yolo检测置信度阈值: {self.conf_threshold}"
        )
        print(
            f"正脸过滤: {'启用' if frontal_only else '禁用'}, 正脸阈值: {frontal_threshold}"
        )

        self.streams = {}
        self.is_running = False
        self.face_queue = queue.Queue()

    def set_hardware_acceleration(self, cap, backend=None):
        """设置视频解码硬件加速后端"""
        try:
            # 智能自动选择
            if backend is None:
                if torch.cuda.is_available():
                    # 注意: 这需要 OpenCV 编译时开启 CUDA 支持
                    # 如果标准的 opencv-python 包不支持，可能无法生效或回退到 CPU
                    try:
                        # 尝试检测 OpenCV 是否有 CUDA 相关的常量
                        if hasattr(cv2, "VIDEO_ACCELERATION_CUDA"):
                            backend = "cuda"
                        else:
                            # 很多旧版或标准版 OpenCV 没有暴露这个常量，但底层可能支持
                            # 这里为了安全起见，我们暂不强制设置为 cuda，除非用户明确指定
                            # 或者我们可以尝试设置为 'cuda' 字符串让后续逻辑处理
                            pass
                    except Exception:
                        pass

                # 如果没选定 CUDA，尝试检测 VAAPI (仅限 Linux)
                if backend is None and os.path.exists("/dev/dri/renderD128"):
                    backend = "vaapi"

            if backend is None:
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
            elif backend == "cuda":
                # 尝试使用 CUDA，如果常量不存在则尝试使用魔法数字 7 (OpenCV 4.8+)
                cuda_accel = getattr(cv2, "VIDEO_ACCELERATION_CUDA", 7)
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cuda_accel)
            elif backend == "vaapi":
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_VAAPI)
            elif backend == "dxva2":
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_DXVA2)
            elif backend == "d3d11":
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11)
            else:
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE)

            backend_name = backend if backend else "Default (ANY)"
            print(f"视频解码方式: {backend_name}")
        except Exception as e:
            print(f"硬件加速设置失败: {e}")
        return cap

    def add_stream(self, stream_id, source, stream_name=None, backend=None):
        """添加视频流"""
        if stream_name is None:
            stream_name = f"stream_{stream_id}"

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"无法打开视频流: {source}")
            return False

        cap = self.set_hardware_acceleration(cap, backend)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        self.streams[stream_id] = {
            "cap": cap,
            "name": stream_name,
            "source": source,
            "backend": backend,
            "frame_count": 0,
            "face_count": 0,
            "filtered_face_count": 0,
            "fps": fps,
            "detect_interval": int(fps),
            "last_detect_time": 0,
        }
        print(f"已添加视频流: {stream_name} (ID: {stream_id})")
        return True

    def is_frontal_face(self, bbox, keypoints, debug=False):
        """判断检测到的人脸是否为正脸"""
        if keypoints is None or len(keypoints) < 2:
            x, y, w, h = bbox
            aspect_ratio = w / h if h > 0 else 0
            return 0.7 <= aspect_ratio <= 1.3

        left_eye = keypoints[0]
        right_eye = keypoints[1]
        eye_distance = abs(right_eye[0] - left_eye[0])
        x, y, w, h = bbox

        if w > 0:
            eye_ratio = eye_distance / w
            return eye_ratio >= self.frontal_threshold
        return False

    def detect_faces_yolo(self, frame, conf_threshold=0.5, debug=False):
        """使用YOLOv8进行人脸检测"""
        h, w = frame.shape[:2]
        h_aligned = (h + 31) // 32 * 32
        w_aligned = (w + 31) // 32 * 32
        results = self.model(
            frame,
            verbose=False,
            device=self.device,
            conf=conf_threshold,
            imgsz=(h_aligned, w_aligned),
        )

        faces = []
        total_detected = 0
        filtered_count = 0

        for result in results:
            boxes = result.boxes
            keypoints_data = result.keypoints if hasattr(result, "keypoints") else None

            if boxes is not None:
                for idx, box in enumerate(boxes):
                    class_id = int(box.cls[0])
                    if class_id == 0:
                        total_detected += 1
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)

                        keypoints = None
                        if keypoints_data is not None and keypoints_data.xy is not None:
                            try:
                                kpts = keypoints_data.xy[idx].cpu().numpy()
                                keypoints = kpts.tolist()
                            except Exception:
                                pass

                        if self.frontal_only:
                            if not self.is_frontal_face(
                                (x, y, w, h), keypoints, debug=debug
                            ):
                                filtered_count += 1
                                continue

                        faces.append((x, y, w, h))

        return faces, total_detected, filtered_count

    def detect_faces(self, frame, conf_threshold=0.5, debug=False):
        """人脸检测统一接口"""
        return self.detect_faces_yolo(frame, conf_threshold, debug=debug)

    def save_face(self, face_img, stream_id, face_index):
        """保存检测到的人脸图片"""
        stream_name = self.streams[stream_id]["name"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{stream_name}_face_{face_index}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, face_img)
        return filepath

    def save_background(self, frame, stream_id, face_index):
        """保存原图（背景图）"""
        stream_name = self.streams[stream_id]["name"]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{stream_name}_bg_{face_index}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, frame)
        return filepath

    def process_stream(self, stream_id):
        """处理单个视频流"""
        stream_info = self.streams[stream_id]
        cap = stream_info["cap"]

        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                print(f"视频流 {stream_info['name']} 读取失败，尝试重新连接...")
                time.sleep(2)
                cap.release()
                cap = cv2.VideoCapture(stream_info["source"])
                if cap.isOpened():
                    stream_info["cap"] = cap
                    print(f"视频流 {stream_info['name']} 重新连接成功")
                continue

            stream_info["frame_count"] += 1
            current_time = time.time()

            if current_time - stream_info.get("last_detect_time", 0) >= 1.0:
                debug = stream_info.get("last_detect_time", 0) == 0
                stream_info["last_detect_time"] = current_time
                faces, total_detected, filtered_count = self.detect_faces(
                    frame, conf_threshold=self.conf_threshold, debug=debug
                )
                stream_info["filtered_face_count"] += filtered_count

                for i, (x, y, w, h) in enumerate(faces):
                    expand_pixels = self.FACE_EXPAND_PIXELS
                    x_expanded = max(0, x - expand_pixels)
                    y_expanded = max(0, y - expand_pixels)
                    w_expanded = min(frame.shape[1] - x_expanded, w + 2 * expand_pixels)
                    h_expanded = min(frame.shape[0] - y_expanded, h + 2 * expand_pixels)

                    face_img = frame[
                        y_expanded : y_expanded + h_expanded,
                        x_expanded : x_expanded + w_expanded,
                    ]
                    filepath = self.save_face(face_img, stream_id, i)
                    # 保存原图（背景图）
                    background_path = self.save_background(frame, stream_id, i)
                    stream_info["face_count"] += 1

                    self.face_queue.put(
                        {
                            "stream_id": stream_id,
                            "stream_name": stream_info["name"],
                            "filepath": filepath,
                            "background_path": background_path,
                            "timestamp": datetime.now(),
                            "bbox": (x, y, w, h),
                        }
                    )

            time.sleep(0.03)

        cap.release()
        print(f"视频流 {stream_info['name']} 处理结束")

    def start_detection(self, test_duration=None):
        """开始检测所有视频流"""
        self.start_detection_with_callback(None, test_duration)

    def start_detection_with_callback(self, callback=None, test_duration=None):
        """开始检测所有视频流（带回调）"""
        if not self.streams:
            print("没有可用的视频流")
            return

        self.is_running = True
        threads = []

        for stream_id in self.streams:
            thread = threading.Thread(target=self.process_stream, args=(stream_id,))
            thread.daemon = True
            thread.start()
            threads.append(thread)

        print(f"已启动 {len(threads)} 个视频流的人脸检测")
        start_time = time.time()

        try:
            while self.is_running:
                if test_duration and (time.time() - start_time) >= test_duration:
                    print(f"\n测试时间已到({test_duration}秒)，自动停止检测...")
                    self.stop_detection()
                    break

                try:
                    face_info = self.face_queue.get(timeout=1)
                    if callback:
                        callback(face_info)
                    else:
                        print(
                            f"检测到人脸 - 流: {face_info['stream_name']}, "
                            f"保存路径: {face_info['filepath']}"
                        )
                except queue.Empty:
                    continue
        except KeyboardInterrupt:
            print("接收到中断信号，停止检测...")
            self.stop_detection()

        for thread in threads:
            thread.join()

    def stop_detection(self):
        """停止检测"""
        self.is_running = False
        cv2.destroyAllWindows()

    def get_statistics(self):
        """获取统计信息"""
        stats = {}
        total_faces = 0
        total_filtered = 0
        for stream_id, info in self.streams.items():
            stats[stream_id] = {
                "name": info["name"],
                "faces_detected": info["face_count"],
                "faces_filtered": info.get("filtered_face_count", 0),
            }
            total_faces += info["face_count"]
            total_filtered += info.get("filtered_face_count", 0)
        stats["total_faces"] = total_faces
        stats["total_filtered"] = total_filtered
        return stats
