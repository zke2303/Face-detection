"""
YOLOv8 人脸检测器 (RKNN NPU 加速版)

该模块实现了在瑞芯微 (Rockchip) NPU 上运行 YOLOv8 人脸检测的逻辑。
支持 RK3588, RK3568, RK3566 等系列芯片。
"""

import os
import cv2
import numpy as np
import time
from datetime import datetime
import threading
import queue

# 尝试导入 rknnlite (用于板卡端运行)
try:
    from rknnlite.api import RKNNLite

    RKNN_AVAILABLE = True
    RKNN_TYPE = "lite"
except ImportError:
    try:
        from rknn.api import RKNN as RKNNLite

        RKNN_AVAILABLE = True
        RKNN_TYPE = "full"
    except ImportError:
        RKNN_AVAILABLE = False
        RKNN_TYPE = None


class RKNNFaceDetector:
    """针对瑞芯微 NPU 优化的 YOLOv8 人脸检测器"""

    def __init__(
        self,
        model_path,
        conf_threshold=0.5,
        iou_threshold=0.45,
        target_platform="rk3588",
        input_size=640,
    ):
        if not RKNN_AVAILABLE:
            raise ImportError(
                "未发现 rknn-toolkit 或 rknn-toolkit-lite，请在 Rockchip 环境下运行。"
            )

        self.rknn = RKNNLite()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_platform = target_platform
        self.use_original_size = input_size == 0

        print(f"正在加载 RKNN 模型: {model_path} ...")
        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            print("加载 RKNN 模型失败！")
            exit(ret)

        print("正在初始化 RKNN 运行环境...")

        if RKNN_TYPE == "lite":
            ret = self.rknn.init_runtime()
        else:
            try:
                ret = self.rknn.init_runtime(target=target_platform, device_id=0)
            except Exception:
                ret = self.rknn.init_runtime()

        if ret != 0:
            print("初始化 RKNN 环境失败！")
            exit(ret)

        print(f"✅ RKNN NPU 硬件环境加载成功 (API: {RKNN_TYPE})")

        self.input_width = input_size if input_size > 0 else 640
        self.input_height = input_size if input_size > 0 else 640
        if self.use_original_size:
            print(f"RKNN 模型加载完成，使用原图尺寸")
        else:
            print(
                f"RKNN 模型加载完成，输入尺寸: {self.input_width}x{self.input_height}"
            )

    def preprocess(self, img):
        """图像预处理 (Letterbox 或原图)"""
        img_h, img_w = img.shape[:2]

        if self.use_original_size:
            # 使用原图尺寸，直接返回
            return img, 1.0, (0, 0)

        scale = min(self.input_width / img_w, self.input_height / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        top = (self.input_height - new_h) // 2
        left = (self.input_width - new_w) // 2
        canvas[top : top + new_h, left : left + new_w] = resized_img

        return canvas, scale, (left, top)

    def postprocess(self, outputs, scale, pad):
        """后处理解析 RKNN 输出"""
        output = outputs[0]
        if output.shape[0] == 1:
            output = output[0]
        output = output.transpose(1, 0)

        boxes = []
        confidences = []
        keypoints_list = []
        left, top = pad

        for i in range(output.shape[0]):
            pred = output[i]
            score = pred[4]
            if score > self.conf_threshold:
                cx, cy, w, h = pred[0:4]
                x1 = (cx - w / 2 - left) / scale
                y1 = (cy - h / 2 - top) / scale
                width = w / scale
                height = h / scale

                boxes.append([int(x1), int(y1), int(width), int(height)])
                confidences.append(float(score))

                if len(pred) > 5:
                    kpts = pred[5:].reshape(-1, 2)
                    kpts[:, 0] = (kpts[:, 0] - left) / scale
                    kpts[:, 1] = (kpts[:, 1] - top) / scale
                    keypoints_list.append(kpts.tolist())
                else:
                    keypoints_list.append(None)

        indices = cv2.dnn.NMSBoxes(
            boxes, confidences, self.conf_threshold, self.iou_threshold
        )

        final_faces = []
        if len(indices) > 0:
            for i in indices.flatten():
                final_faces.append(
                    {
                        "bbox": boxes[i],
                        "score": confidences[i],
                        "keypoints": keypoints_list[i],
                    }
                )

        return final_faces

    def detect(self, frame):
        """执行推理"""
        input_data, scale, pad = self.preprocess(frame)
        # RKNN 需要 4 维输入 [N, H, W, C]
        if len(input_data.shape) == 3:
            input_data = np.expand_dims(input_data, axis=0)
        outputs = self.rknn.inference(inputs=[input_data], data_format="nhwc")
        faces_data = self.postprocess(outputs, scale, pad)
        return faces_data

    def release(self):
        self.rknn.release()


class MultiStreamFaceDetectorRKNN:
    """多路视频流人脸检测器 (RKNN NPU 加速版)"""

    FACE_EXPAND_PIXELS = 80

    def __init__(
        self,
        output_dir="detected_faces_rknn",
        model_path="yolov8n-face.rknn",
        conf_threshold=0.5,
        frontal_only=True,
        frontal_threshold=0.3,
        target_platform="rk3588",
        input_size=640,
    ):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        self.detector = RKNNFaceDetector(
            model_path,
            conf_threshold,
            target_platform=target_platform,
            input_size=input_size,
        )
        self.conf_threshold = conf_threshold
        self.frontal_only = frontal_only
        self.frontal_threshold = frontal_threshold

        self.streams = {}
        self.is_running = False
        self.face_queue = queue.Queue()

    def set_hardware_acceleration(self, cap, backend=None):
        """设置视频解码硬件加速后端"""
        try:
            if backend is None:
                cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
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

    def _create_capture(self, source, backend):
        """创建视频捕获对象，支持 GStreamer/RKMPP/FFmpeg"""

        # 针对 Rockchip 平台的 FFmpeg 硬件解码支持
        if backend == "ffmpeg":
            if isinstance(source, str):
                print("正在尝试 FFmpeg 硬件解码 (RKMPP)...")
                # 优先尝试 HEVC (H.265)，因为这是常见的监控格式且之前有相关错误
                # 注意: OPENCV_FFMPEG_CAPTURE_OPTIONS 环境变量用于传递 FFmpeg 选项
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp|video_codec;hevc_rkmpp"
                )
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    # 注意：isOpened 不一定代表解码器初始化成功，往往需要读一帧才知道
                    # 但在这里我们只能做到这一步
                    print("FFmpeg: 已尝试配置 hevc_rkmpp")
                    return self.set_hardware_acceleration(cap, backend)

                # 如果失败，尝试 H.264
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp|video_codec;h264_rkmpp"
                )
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    print("FFmpeg: 已尝试配置 h264_rkmpp")
                    return self.set_hardware_acceleration(cap, backend)
            else:
                # 非文件/RTSP源 (如USB摄像头)，直接使用 FFmpeg 后端但不强制编解码器
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                if cap.isOpened():
                    return self.set_hardware_acceleration(cap, backend)

            # 如果失败，尝试 H.264
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|video_codec;h264_rkmpp"
            )
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if cap.isOpened():
                print("FFmpeg: 已尝试配置 h264_rkmpp")
                return self.set_hardware_acceleration(cap, backend)

        # 针对 Rockchip 平台的 GStreamer 硬件解码支持
        if (
            backend == "rkmpp"
            and isinstance(source, str)
            and source.startswith("rtsp://")
        ):
            # 尝试构建 H.265 硬件解码管道 (优先尝试 H.265，因为日志显示 hevc 错误)
            pipeline = (
                f"rtspsrc location={source} latency=200 ! "
                "rtph265depay ! h265parse ! mppvideodec ! "
                "videoconvert ! appsink"
            )
            print(f"尝试使用 GStreamer (RKMPP H.265) 管道: {pipeline}")
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap

            # 如果 H.265 失败，尝试 H.264
            pipeline_h264 = (
                f"rtspsrc location={source} latency=200 ! "
                "rtph264depay ! h264parse ! mppvideodec ! "
                "videoconvert ! appsink"
            )
            print(f"尝试使用 GStreamer (RKMPP H.264) 管道: {pipeline_h264}")
            cap = cv2.VideoCapture(pipeline_h264, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap

            print("GStreamer 管道打开失败，回退到默认后端")

        cap = cv2.VideoCapture(source)
        return self.set_hardware_acceleration(cap, backend)

    def add_stream(self, stream_id, source, stream_name=None, backend=None):
        if stream_name is None:
            stream_name = f"stream_{stream_id}"

        cap = self._create_capture(source, backend)
        if not cap.isOpened():
            print(f"无法打开视频流: {source}")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS) or 25

        self.streams[stream_id] = {
            "cap": cap,
            "name": stream_name,
            "source": source,
            "backend": backend,
            "frame_count": 0,
            "face_count": 0,
            "filtered_face_count": 0,
            "last_detect_time": 0,
        }
        return True

    def is_frontal_face(self, bbox, keypoints):
        """判断是否为正脸"""
        if keypoints is None or len(keypoints) < 2:
            x, y, w, h = bbox
            aspect_ratio = w / h if h > 0 else 0
            return 0.7 <= aspect_ratio <= 1.3

        left_eye = keypoints[0]
        right_eye = keypoints[1]
        eye_distance = abs(right_eye[0] - left_eye[0])
        face_width = bbox[2]

        if face_width > 0:
            eye_ratio = eye_distance / face_width
            return eye_ratio >= self.frontal_threshold
        return False

    def detect_faces(self, frame, debug=False):
        """执行检测并过滤"""
        faces_data = self.detector.detect(frame)

        final_faces = []
        total_detected = len(faces_data)
        filtered_count = 0

        for item in faces_data:
            bbox = item["bbox"]
            kpts = item["keypoints"]

            if self.frontal_only:
                if not self.is_frontal_face(bbox, kpts):
                    filtered_count += 1
                    continue

            final_faces.append(bbox)

        return final_faces, total_detected, filtered_count

    def save_face(self, face_img, stream_id, face_index):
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
                cap = self._create_capture(
                    stream_info["source"], stream_info["backend"]
                )
                if cap.isOpened():
                    stream_info["cap"] = cap
                    print(f"视频流 {stream_info['name']} 重新连接成功")
                continue

            stream_info["frame_count"] += 1
            current_time = time.time()

            if current_time - stream_info.get("last_detect_time", 0) >= 0.0:
                stream_info["last_detect_time"] = current_time
                faces, total_detected, filtered_count = self.detect_faces(frame)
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

            time.sleep(0.001)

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
        self.is_running = False
        for stream_id in self.streams:
            self.streams[stream_id]["cap"].release()
        self.detector.release()

    def get_statistics(self):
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
