# 双目重建代码布局

生产头文件直接放在 include/，实现放在 src/，分别使用 .h 和 .cc。
文件和类型采用 UpperCamelCase；遵循 Google C++ 的函数 UpperCamelCase、
变量/参数 snake_case、类成员 trailing underscore，访问器可用 snake_case。
文件名 UpperCamelCase 是本项目按用户要求采用的命名约定。
.clang-format 继承 Google，80 列、两空格缩进。

- StereoMatch.h/.cc：SGBM、S2M2、IGEV-Stereo，含预处理、TensorRT 和 CPU-only fallback。
- Reconstruction.h/.cc：校正、反投影、位姿缓存、关键帧和体素地图。
- TsdfMap.h/.cc：TSDF 表面融合。
- PointCloudBa.h/.cc：点云 BA。
- SubmapMapper.h/.cc：子图、归档和地图快照。
- RawCloudWriter.h/.cc：世界系点云导出与 0.05m 可配置全局体素滤波。
- StereoReconstructionNode.cc：ROS 接口、线程和重建流程。
- StereoBaOffline.cc：离线优化入口。

StereoMatchBase<Derived> 通过 CRTP 调用具体后端的私有 Impl 钩子。
三个后端均无虚函数；不要通过 CRTP 基类指针持有或删除对象。
StereoMatch 用 std::variant 持有三种具体后端的 unique_ptr，
std::visit 把启动参数选择分派到对应 CRTP 接口。此处保留运行时算法选择，
并不是把运行时参数伪装成编译期常量。TensorRT 的 ILogger override 是 SDK 要求。

外部使用 #include "StereoMatch.h"，创建 StereoMatch 或 CreateStereoMatch。
backend 接受 sgbm、s2m2、igev，以及别名 igev-stereo。
ROS 参数、可执行文件名、话题和服务名称保持原约定。
