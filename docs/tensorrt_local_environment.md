# TensorRT 环境

当前 WSL 环境：CUDA Toolkit 12.1、TensorRT 11.3.0.99。
SDK 为 /home/ros/lib/TensorRT-11.3.0.99，CUDA 为 /usr/local/cuda-12.1。
先 source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh。
构建设置 STEREO_RECON_ENABLE_TENSORRT=ON、TensorRT_ROOT 和 CUDA_ROOT；
OFF 时保留 SGBM，神经网络后端会明确报错。

IGEV 和 S2M2 在 StereoMatch.cc 复用命名张量 TensorRT runtime，
支持 TensorRT 10/11、enqueueV3、静态尺寸或解析动态尺寸。
每个实例拥有独立 context、stream、缓冲区，输入补边后裁回原始分辨率。
输入 UINT8/FP16/FP32、张量名称和质量输出需与 engine 契约一致。
模型不随包安装；不要把旧 GPU/旧 TensorRT 的序列化 engine 默认当作兼容。

当前本机 Python 环境 /home/ros/.venvs/msckf-trt11 可生成合成测试 engine：

    /home/ros/.venvs/msckf-trt11/bin/python -s test/build_tensorrt_smoke_engines.py /tmp/stereo_test_engines
    STEREO_RECON_TRT_SMOKE_DIR=/tmp/stereo_test_engines ctest --test-dir ../../build/stereo_recon --output-on-failure

这些测试检查实际 GPU 数据传输、推理、裁剪与质量掩码，不评估训练模型深度精度。
真实模型需另行提供，路径在 stereo.s2m2.engine_path / stereo.igev.engine_path 中设置。
