"""
YOLOv8 PyTorch 模型转 RKNN 格式转换工具

该脚本演示如何将 yolov8n-face.pt 转换为适合 Rockchip NPU (如 RK3588) 运行的 .rknn 格式。
需要安装 rknn-toolkit2 (PC端) 或相关转换库。
"""

import sys
import os

try:
    from rknn.api import RKNN
except ImportError:
    print("错误: 未安装 rknn-toolkit2。")
    print("请在 PC 端环境中安装 (Ubuntu 开发机):")
    print("pip install rknn-toolkit2")
    sys.exit(1)

def convert_yolo_to_rknn(pt_model_path, rknn_model_path, target_platform='rk3588'):
    # 初始化 RKNN 对象
    rknn = RKNN(verbose=True)

    # 1. 配置 NPU 参数
    print('--> Config RKNN')
    rknn.config(
        mean_values=[[0, 0, 0]], 
        std_values=[[255, 255, 255]],
        target_platform=target_platform
    )

    # 2. 加载 ONNX 模型 (YOLOv8 通常先导出为 ONNX)
    # 注意：YOLOv8 .pt 建议通过 ultralytics 导出为 onnx 后在此加载
    onnx_path = pt_model_path.replace('.pt', '.onnx')
    print(f'--> Loading ONNX: {onnx_path}')
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print('加载 ONNX 失败！')
        return

    # 3. 构建 RKNN 模型
    print('--> Building RKNN')
    ret = rknn.build(do_quantization=True, dataset='./dataset.txt') # dataset.txt 用于量化校准
    if ret != 0:
        print('构建 RKNN 失败！')
        return

    # 4. 导出 RKNN 模型
    print('--> Exporting RKNN')
    ret = rknn.export_rknn(rknn_model_path)
    if ret != 0:
        print('导出 RKNN 失败！')
        return

    print(f'转换完成！模型已保存至: {rknn_model_path}')
    rknn.release()

if __name__ == '__main__':
    # 1. 设置路径
    onnx_model = './models/yolov8n-face-lindevs.onnx'
    rknn_model = './models/yolov8n-face.rknn'
    
    # 2. 如果您之前还没导出 ONNX，请确保该文件存在
    if not os.path.exists(onnx_model):
        print(f"错误: 找不到 {onnx_model}。请先确保该文件已拷贝到此目录。")
        exit(1)

    print(f'开始转换: {onnx_model} -> {rknn_model}')
    
    # 3. 执行转换 (针对 RK3588/RK3568)
    rknn = RKNN(verbose=False)
    
    # 配置 NPU
    rknn.config(
        mean_values=[[0, 0, 0]], 
        std_values=[[255, 255, 255]],
        target_platform='rk3588' # 如果是 RK3568 请改为 'rk3568'
    )

    # 加载
    if rknn.load_onnx(model=onnx_model) != 0:
        print('加载 ONNX 失败！')
        exit(1)

    # 构建 (不带量化，先跑通逻辑)
    if rknn.build(do_quantization=False) != 0:
        print('构建 RKNN 失败！')
        exit(1)

    # 导出
    if rknn.export_rknn(rknn_model) != 0:
        print('导出 RKNN 失败！')
        exit(1)

    print(f'✅ 成功! 已生成 {rknn_model}')
    rknn.release()
