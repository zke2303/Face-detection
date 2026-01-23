"""
异步多线程人脸识别管道

使用生产者-消费者模式，主线程负责视频解码和YOLO检测，
识别线程负责调用旷世Face++ API进行人脸识别。

支持模型格式:
- .pt: ultralytics YOLO (PyTorch)
- .rknn: RKNN NPU 加速 (Rockchip)
"""

import cv2
import os
import time
import threading
import queue
import numpy as np
from datetime import datetime
from dataclasses import dataclass
from typing import Callable, Optional, Union, List, Any


@dataclass
class FaceDetectionItem:
    """人脸检测数据项（队列中传递的数据结构）"""
    frame_id: int              # 帧序号
    face_img: np.ndarray       # 裁剪的人脸区域
    bbox: tuple                # 边界框坐标 (x1, y1, x2, y2)
    timestamp: datetime        # 检测时间戳
    confidence: float          # YOLO 检测置信度
    original_frame: Optional[np.ndarray] = None  # 原始帧（可选，用于背景图）


class AsyncFaceRecognitionPipeline:
    """
    异步人脸识别管道
    
    使用多线程实现视频解码、YOLO检测与人脸识别的解耦，
    通过队列实现线程间通信，缓解CPU解码压力。
    
    使用示例:
        def face_recognize(image: np.ndarray) -> dict:
            # 调用旷世 Face++ API
            ...
            return {"person_id": "xxx", "confidence": 0.95}
        
        pipeline = AsyncFaceRecognitionPipeline(
            video_source=0,
            model_path="yolov8n-face.pt",
            recognize_func=face_recognize,
        )
        pipeline.run()
    """
    
    def __init__(
        self,
        video_source: Union[str, int],
        model_path: str = "yolov8n.pt",
        queue_size: int = 10,
        yolo_conf_threshold: float = 0.5,
        recognize_func: Optional[Callable[[np.ndarray], dict]] = None,
        num_recognition_workers: int = 1,
        save_background: bool = False,
        use_hw_decoder: bool = True,
        decoder_codec: str = "auto",
        output_dir: str = "faces_output",
    ):
        """
        初始化异步人脸识别管道
        
        Args:
            video_source: 视频源（摄像头索引、文件路径或RTSP URL）
            model_path: YOLO模型路径
            queue_size: 队列大小，防止内存溢出
            yolo_conf_threshold: YOLO检测置信度阈值
            recognize_func: 人脸识别回调函数，接收np.ndarray返回dict
            num_recognition_workers: 识别线程数量
            save_background: 是否保存原始帧
            use_hw_decoder: 是否使用硬件解码 (RKMPP)
            decoder_codec: 解码器编码格式 (auto, h264, hevc)
            output_dir: 人脸图片输出目录
        """
        self.video_source = video_source
        self.model_path = model_path
        self.queue_size = queue_size
        self.yolo_conf_threshold = yolo_conf_threshold
        self.recognize_func = recognize_func or self._default_recognize
        self.num_recognition_workers = num_recognition_workers
        self.save_background = save_background
        self.use_hw_decoder = use_hw_decoder
        self.decoder_codec = decoder_codec
        self.output_dir = output_dir
        
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 线程控制
        self._stop_event = threading.Event()
        self._face_queue: queue.Queue[FaceDetectionItem] = queue.Queue(maxsize=queue_size)
        self._recognition_threads: List[threading.Thread] = []
        
        # 统计信息
        self._stats_lock = threading.Lock()
        self._stats = {
            "frames_processed": 0,
            "faces_detected": 0,
            "faces_recognized": 0,
            "queue_full_count": 0,
            "recognition_errors": 0,
        }
        
        # 检测模型（延迟加载）
        self._model: Optional[Any] = None
        self._rknn_detector: Optional[Any] = None
        self._is_rknn = model_path.endswith(".rknn")
        self._cap: Optional[cv2.VideoCapture] = None
        
        print(f"[Pipeline] 初始化完成")
        print(f"  - 视频源: {video_source}")
        print(f"  - 模型: {model_path}")
        print(f"  - 模型类型: {'RKNN NPU' if self._is_rknn else 'ultralytics YOLO'}")
        print(f"  - 队列大小: {queue_size}")
        print(f"  - 识别线程数: {num_recognition_workers}")
    
    def _default_recognize(self, image: np.ndarray) -> dict:
        """默认识别函数（仅用于测试）"""
        time.sleep(0.1)  # 模拟 API 延迟
        return {"status": "mock", "message": "请提供真实的识别函数"}
    
    def _load_model(self) -> None:
        """加载检测模型 (YOLO 或 RKNN)"""
        if self._is_rknn:
            # RKNN NPU 模式
            if self._rknn_detector is None:
                print(f"[Pipeline] 正在加载 RKNN 模型: {self.model_path}")
                from .detectors.rknn_detector import RKNNFaceDetector
                self._rknn_detector = RKNNFaceDetector(
                    model_path=self.model_path,
                    conf_threshold=self.yolo_conf_threshold,
                )
                print(f"[Pipeline] RKNN 模型加载完成")
        else:
            # ultralytics YOLO 模式
            if self._model is None:
                print(f"[Pipeline] 正在加载 YOLO 模型: {self.model_path}")
                from ultralytics import YOLO
                self._model = YOLO(self.model_path)
                print(f"[Pipeline] YOLO 模型加载完成")
    
    def _open_video_source(self) -> bool:
        """打开视频源（支持 RK3588 硬件解码）"""
        print(f"[Pipeline] 正在打开视频源: {self.video_source}")
        
        # 启用硬件解码时，尝试使用 RK3588VideoCapture
        if self.use_hw_decoder:
            try:
                from .utils.rk3588_decoder import create_rk3588_capture
                self._cap = create_rk3588_capture(
                    source=self.video_source,
                    backend="rkmpp",
                    codec=self.decoder_codec,
                    rtsp_transport="tcp",
                )
                if self._cap.isOpened():
                    info = self._cap.get_info()
                    print(f"[Pipeline] 视频源已打开 (硬件解码)")
                    print(f"  - 分辨率: {info.get('width', 0)}x{info.get('height', 0)}")
                    print(f"  - 解码后端: {info.get('backend', 'unknown')}")
                    print(f"  - 硬件加速: {'是' if info.get('using_hardware', False) else '否'}")
                    return True
            except ImportError as e:
                print(f"[Pipeline] 警告: 无法加载 RK3588 解码器，回退到软件解码: {e}")
            except Exception as e:
                print(f"[Pipeline] 警告: RK3588 硬件解码失败，回退到软件解码: {e}")
        
        # 回退到标准 OpenCV 解码
        self._cap = cv2.VideoCapture(self.video_source)
        
        if not self._cap.isOpened():
            print(f"[Pipeline] 错误: 无法打开视频源 {self.video_source}")
            return False
        
        # 获取视频信息
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[Pipeline] 视频源已打开: {width}x{height} @ {fps:.1f}fps")
        return True
    
    def _update_stats(self, key: str, delta: int = 1) -> None:
        """线程安全地更新统计信息"""
        with self._stats_lock:
            self._stats[key] += delta
    
    def _producer_loop(self) -> None:
        """
        生产者循环（主线程执行）
        
        负责：视频解码 + YOLO检测 + 将结果放入队列
        """
        frame_id = 0
        
        print("[Producer] 生产者循环开始")
        while not self._stop_event.is_set():
            print("[Producer] 正在读取视频帧...")
            ret, frame = self._cap.read()
            
            if not ret:
                print("[Producer] 视频读取失败")
                # 视频结束或读取失败
                if isinstance(self.video_source, str) and not self.video_source.startswith("rtsp"):
                    print("[Producer] 视频文件已结束")
                    break
                else:
                    # RTSP/摄像头可能是暂时性错误，继续尝试
                    time.sleep(0.1)
                    continue
            
            print(f"[Producer] 读取成功, 帧ID: {frame_id}")
            frame_id += 1
            self._update_stats("frames_processed")
            
            # 检测人脸
            try:
                if self._is_rknn:
                    # RKNN 检测
                    print("[Producer] 开始 RKNN 推理...")
                    start_t = time.time()
                    faces_data = self._rknn_detector.detect(frame)
                    print(f"[Producer] RKNN 推理完成, 耗时: {(time.time() - start_t)*1000:.1f}ms, 检测到: {len(faces_data)}")
                    
                    for item in faces_data:
                        bbox = item["bbox"]  # [x, y, w, h]
                        conf = item["score"]
                        x, y, w, h = bbox
                        x1, y1, x2, y2 = x, y, x + w, y + h
                        
                        # 扩展人脸区域
                        expand = 40
                        x1_exp = max(0, x1 - expand)
                        y1_exp = max(0, y1 - expand)
                        x2_exp = min(frame.shape[1], x2 + expand)
                        y2_exp = min(frame.shape[0], y2 + expand)
                        
                        face_img = frame[y1_exp:y2_exp, x1_exp:x2_exp].copy()
                        
                        if face_img.size == 0:
                            continue
                        
                        self._update_stats("faces_detected")
                        
                        detection_item = FaceDetectionItem(
                            frame_id=frame_id,
                            face_img=face_img,
                            bbox=(x1, y1, x2, y2),
                            timestamp=datetime.now(),
                            confidence=conf,
                            original_frame=frame.copy() if self.save_background else None,
                        )
                        
                        self._enqueue_face(detection_item)
                else:
                    # ultralytics YOLO 检测
                    results = self._model(frame, conf=self.yolo_conf_threshold, verbose=False)
                    
                    if results and len(results) > 0:
                        result = results[0]
                        
                        if result.boxes is not None and len(result.boxes) > 0:
                            for box in result.boxes:
                                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                                conf = float(box.conf[0])
                                
                                # 扩展人脸区域
                                expand = 40
                                x1_exp = max(0, x1 - expand)
                                y1_exp = max(0, y1 - expand)
                                x2_exp = min(frame.shape[1], x2 + expand)
                                y2_exp = min(frame.shape[0], y2 + expand)
                                
                                face_img = frame[y1_exp:y2_exp, x1_exp:x2_exp].copy()
                                
                                if face_img.size == 0:
                                    continue
                                
                                self._update_stats("faces_detected")
                                
                                detection_item = FaceDetectionItem(
                                    frame_id=frame_id,
                                    face_img=face_img,
                                    bbox=(x1, y1, x2, y2),
                                    timestamp=datetime.now(),
                                    confidence=conf,
                                    original_frame=frame.copy() if self.save_background else None,
                                )
                                
                                self._enqueue_face(detection_item)
                                
            except Exception as e:
                print(f"[Producer] 检测错误: {e}")
                continue
        
        print("[Producer] 生产者循环已退出")
    
    def _enqueue_face(self, item: FaceDetectionItem) -> None:
        """将人脸检测结果放入队列"""
        try:
            self._face_queue.put(item, block=True, timeout=0.1)
        except queue.Full:
            self._update_stats("queue_full_count")
            try:
                self._face_queue.get_nowait()
                self._face_queue.put_nowait(item)
            except queue.Empty:
                pass
    
    def _save_face(self, face_img: np.ndarray, frame_id: int, person_name: str = None) -> str:
        """保存人脸图片到输出目录"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if person_name:
            # 清理文件名中的非法字符
            safe_name = "".join(c for c in person_name if c.isalnum() or c in (' ', '-', '_')).strip()
            filename = f"face_{frame_id}_{safe_name}_{timestamp}.jpg"
        else:
            filename = f"face_{frame_id}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        cv2.imwrite(filepath, face_img)
        return filepath
    
    def _consumer_loop(self, worker_id: int) -> None:
        """
        消费者循环（识别线程执行）
        
        负责：从队列取数据 + 调用识别函数 + 输出结果
        
        Args:
            worker_id: 工作线程ID
        """
        print(f"[Consumer-{worker_id}] 识别线程已启动")
        
        while not self._stop_event.is_set():
            try:
                # 从队列获取数据（带超时，以便检查停止事件）
                item = self._face_queue.get(block=True, timeout=0.5)
            except queue.Empty:
                continue
            
            # 调用识别函数
            try:
                start_time = time.time()
                result = self.recognize_func(item.face_img)
                elapsed_ms = int((time.time() - start_time) * 1000)
                
                self._update_stats("faces_recognized")
                
                # 格式化输出识别结果
                status = result.get("status", "unknown")
                person_name = result.get("person_name")
                
                # 保存人脸图片
                face_path = self._save_face(item.face_img, item.frame_id, person_name if status == "match" else None)
                
                if status == "match":
                    print(
                        f"  ✓ [识别成功] "
                        f"face_id: {result.get('person_id', 'N/A')}, "
                        f"姓名: {person_name}, "
                        f"置信度: {result.get('confidence', 0):.1f}%, "
                        f"分组: {result.get('group_name', 'N/A')}, "
                        f"用时: {result.get('time_ms', elapsed_ms)}ms, "
                        f"图片: {os.path.basename(face_path)}"
                    )
                elif status == "low_confidence":
                    print(
                        f"  - [未识别] "
                        f"最佳匹配: {result.get('person_name', 'N/A')} ({result.get('confidence', 0):.1f}%), "
                        f"用时: {result.get('time_ms', elapsed_ms)}ms"
                    )
                elif status == "no_match":
                    print(f"  - [未识别] 无匹配人脸, 用时: {elapsed_ms}ms")
                elif status == "no_device":
                    print(f"  ! [警告] 无可用的旷视设备")
                else:
                    print(f"  ? [未知状态] {result}")
                
            except Exception as e:
                self._update_stats("recognition_errors")
                print(f"[Consumer-{worker_id}] 识别错误: {e}")
            
            finally:
                # 标记任务完成
                self._face_queue.task_done()
        
        # 停止前清空队列
        while not self._face_queue.empty():
            try:
                item = self._face_queue.get_nowait()
                self._face_queue.task_done()
            except queue.Empty:
                break
        
        print(f"[Consumer-{worker_id}] 识别线程已退出")
    
    def start(self) -> None:
        """启动管道（加载模型、打开视频源、启动识别线程）"""
        self._load_model()
        
        if not self._open_video_source():
            raise RuntimeError(f"无法打开视频源: {self.video_source}")
        
        # 启动识别线程
        for i in range(self.num_recognition_workers):
            t = threading.Thread(
                target=self._consumer_loop,
                args=(i,),
                name=f"RecognitionWorker-{i}",
                daemon=True,
            )
            t.start()
            self._recognition_threads.append(t)
        
        print(f"[Pipeline] 管道已启动，{self.num_recognition_workers} 个识别线程就绪")
    
    def stop(self) -> None:
        """优雅停止所有线程"""
        print("[Pipeline] 正在停止管道...")
        
        # 设置停止事件
        self._stop_event.set()
        
        # 等待识别线程退出
        for t in self._recognition_threads:
            t.join(timeout=2.0)
            if t.is_alive():
                print(f"[Pipeline] 警告: 线程 {t.name} 未能正常退出")
        
        # 释放视频资源
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        
        print("[Pipeline] 管道已停止")
    
    def run(self) -> None:
        """运行管道直到用户中断 (Ctrl+C)"""
        try:
            self.start()
            print("[Pipeline] 开始处理（按 Ctrl+C 停止）...\n")
            
            # 主线程执行生产者循环
            self._producer_loop()
            
        except KeyboardInterrupt:
            print("\n[Pipeline] 接收到中断信号...")
        
        finally:
            self.stop()
            self.print_statistics()
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        with self._stats_lock:
            return self._stats.copy()
    
    def print_statistics(self) -> None:
        """打印统计信息"""
        stats = self.get_statistics()
        print("\n" + "=" * 50)
        print("统计信息:")
        print("=" * 50)
        print(f"  处理帧数: {stats['frames_processed']}")
        print(f"  检测人脸: {stats['faces_detected']}")
        print(f"  识别成功: {stats['faces_recognized']}")
        print(f"  队列溢出: {stats['queue_full_count']}")
        print(f"  识别错误: {stats['recognition_errors']}")
        print("=" * 50)


# ============================================================================
# 使用示例
# ============================================================================

def example_face_recognize(image: np.ndarray) -> dict:
    """
    示例旷世Face++ API调用函数
    
    实际使用时替换为真实的API调用，例如:
    
    import requests
    
    def face_recognize(image: np.ndarray) -> dict:
        _, img_encoded = cv2.imencode('.jpg', image)
        response = requests.post(
            'https://api-cn.faceplusplus.com/facepp/v3/detect',
            data={
                'api_key': 'YOUR_API_KEY',
                'api_secret': 'YOUR_API_SECRET',
            },
            files={'image_file': img_encoded.tobytes()}
        )
        return response.json()
    """
    # 模拟API调用延迟
    time.sleep(0.05)
    return {
        "status": "success",
        "person_id": "mock_person_001",
        "confidence": 0.95,
    }


def main():
    """命令行入口示例"""
    import argparse
    
    parser = argparse.ArgumentParser(description="异步人脸识别管道")
    parser.add_argument("--source", type=str, default="0", help="视频源")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO模型路径")
    parser.add_argument("--queue-size", type=int, default=10, help="队列大小")
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--workers", type=int, default=1, help="识别线程数")
    args = parser.parse_args()
    
    # 处理视频源
    source = int(args.source) if args.source.isdigit() else args.source
    
    # 创建并运行管道
    pipeline = AsyncFaceRecognitionPipeline(
        video_source=source,
        model_path=args.model,
        queue_size=args.queue_size,
        yolo_conf_threshold=args.conf_thresh,
        recognize_func=example_face_recognize,  # 替换为真实的识别函数
        num_recognition_workers=args.workers,
    )
    
    pipeline.run()


if __name__ == "__main__":
    main()
