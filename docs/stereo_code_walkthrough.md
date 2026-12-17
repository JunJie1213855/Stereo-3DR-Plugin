# Stereo 代码阅读指南

完整目录索引见 [CodeLayout.md](CodeLayout.md)。

1. 从 src/StereoReconstructionNode.cc 的 ProcessFrame 阅读。回调只把同步图像放入有界队列；
   工作线程按采集时间等待位姿，然后校正、匹配、反投影。generation 防止旧任务写入重置后的地图。
2. include/StereoMatch.h 定义 StereoMatchBase<Derived> CRTP 接口和三个后端。
   StereoMatch 用 variant 在启动时按参数选择 sgbm、s2m2、igev/igev-stereo；
   Compute 经 visit 进入具体 CRTP 后端，不使用虚基类。
3. src/StereoMatch.cc 包含所有匹配实现。SGBM 将固定点视差除以 16；
   IGEV 使用 RGB FP32 NCHW，S2M2 使用 RGB UINT8 NCHW。
   TensorRtStereoRuntime 管理 CUDA stream、engine、context 和设备缓冲区；
   准备输入、绑定张量、H2D/enqueueV3/D2H 后才裁剪结果和应用质量掩码。
   未启用 TensorRT 的构建仍可运行 SGBM；选择神经网络后端会明确抛出异常。
4. Reconstruction.h/.cc 负责标定、校正、Q 反投影、位姿缓存和体素地图。
   输出为原图分辨率的 float32 像素视差，非法值 NaN；深度单位米。
   校正相机到机体的外参包含逆校正旋转，避免地图方向错误。
5. TsdfMap、PointCloudBa、SubmapMapper 分别负责 TSDF、点云 BA 和子地图管理。
   融合表面通过 /stereo/save_map 导出。RawCloudWriter 单独逐帧导出有效深度反投影点，
   默认使用 0.05m 世界系全局体素滤波（首个观测点），设 0 保留全部观测；
   不受关键帧筛选和 pixel_stride 限制，详见 [raw_world_cloud.md](raw_world_cloud.md)。
6. 已 source 工作空间后运行 python3 scripts/check_cpp_style.py。
   .clang-format 采用 Google、两空格、80 列；文件名按本项目要求为 UpperCamelCase。
   Google 变量采用 snake_case，类成员加尾随下划线，访问器允许 snake_case。
   ROS 自带旧 cpplint 不认识现代 chrono/mutex、可写引用，检查时关闭
   build/c++11 和 runtime/references；逐文件版权检查关闭，许可由 LICENSE.txt 保留。
   TensorRT ILogger 的覆写方法沿用 SDK 名称。
