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
    RKNN_TYPE = 'lite'
except ImportError:
    try:
        from rknn.api import RKNN as RKNNLite
        RKNN_AVAILABLE = True
        RKNN_TYPE = 'full'
    except ImportError:
        RKNN_AVAILABLE = False
        RKNN_TYPE = None


class RKNNFaceDetector:
    """针对瑞芯微 NPU 优化的 YOLOv8 人脸检测器"""
    
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.45, target_platform='rk3588'):
        if not RKNN_AVAILABLE:
            raise ImportError("未发现 rknn-toolkit 或 rknn-toolkit-lite，请在 Rockchip 环境下运行。")
            
        self.rknn = RKNNLite()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_platform = target_platform
        
        print(f"正在加载 RKNN 模型: {model_path} ...")
        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            print("加载 RKNN 模型失败！")
            exit(ret)
            
        print("正在初始化 RKNN 运行环境...")
        
        if RKNN_TYPE == 'lite':
            ret = self.rknn.init_runtime()
        else:
            try:
                ret = self.rknn.init_runtime(target=target_platform, device_id=0)
            except Exception:
                ret = self.rknn.init_runtime()
        
        if ret != 0:
            print("初始化 RKNN 环境失败！")
            exit(ret)
            
        self.input_width = 640
        self.input_height = 640
        print(f"RKNN 模型加载完成，输入尺寸: {self.input_width}x{self.input_height}")

    def preprocess(self, img):
        """图像预处理 (Letterbox)"""
        img_h, img_w = img.shape[:2]
        scale = min(self.input_width / img_w, self.input_height / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        top = (self.input_height - new_h) // 2
        left = (self.input_width - new_w) // 2
        canvas[top:top+new_h, left:left+new_w] = resized_img
        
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
                x1 = (cx - w/2 - left) / scale
                y1 = (cy - h/2 - top) / scale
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
                    
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.iou_threshold)
        
        final_faces = []
        if len(indices) > 0:
            for i in indices.flatten():
                final_faces.append({
                    'bbox': boxes[i],
                    'score': confidences[i],
                    'keypoints': keypoints_list[i]
                })
        
        return final_faces

    def detect(self, frame):
        """执行推理"""
        input_data, scale, pad = self.preprocess(frame)
        outputs = self.rknn.inference(inputs=[input_data])
        faces_data = self.postprocess(outputs, scale, pad)
        return faces_data

    def release(self):
        self.rknn.release()


class MultiStreamFaceDetectorRKNN:
    """多路视频流人脸检测器 (RKNN NPU 加速版)"""
    
    FACE_EXPAND_PIXELS = 80

    def __init__(self, output_dir="detected_faces_rknn", model_path="yolov8n-face.rknn", 
                 conf_threshold=0.5, frontal_only=True, frontal_threshold=0.3, target_platform='rk3588'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        self.detector = RKNNFaceDetector(model_path, conf_threshold, target_platform=target_platform)
        self.conf_threshold = conf_threshold
        self.frontal_only = frontal_only
        self.frontal_threshold = frontal_threshold
        
        self.streams = {}
        self.is_running = False
        self.face_queue = queue.Queue()

    def add_stream(self, stream_id, source, stream_name=None):
        if stream_name is None:
            stream_name = f"stream_{stream_id}"
            
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"无法打开视频流: {source}")
            return False
            
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        
        self.streams[stream_id] = {
            'cap': cap,
            'name': stream_name,
            'source': source,
            'frame_count': 0,
            'face_count': 0,
            'filtered_face_count': 0,
            'last_detect_time': 0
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
            bbox = item['bbox']
            kpts = item['keypoints']
            
            if self.frontal_only:
                if not self.is_frontal_face(bbox, kpts):
                    filtered_count += 1
                    continue
            
            final_faces.append(bbox)
            
        return final_faces, total_detected, filtered_count

    def save_face(self, face_img, stream_id, face_index):
        stream_name = self.streams[stream_id]['name']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{stream_name}_face_{face_index}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, face_img)
        return filepath

    def stop_detection(self):
        self.is_running = False
        for stream_id in self.streams:
            self.streams[stream_id]['cap'].release()
        self.detector.release()
        
    def get_statistics(self):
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
