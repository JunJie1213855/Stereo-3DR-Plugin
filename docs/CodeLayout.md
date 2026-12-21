# 独立重建包代码布局

生产头文件平铺在 include/，实现平铺在 src/，使用 UpperCamelCase 和 .h/.cc。
遵循 Google C++ 命名与格式：两空格、80 列、snake_case 变量及尾随下划线成员。

- StereoMatch.h/.cc：SGBM、IGEV-Stereo、S2M2；CRTP + variant，含 TensorRT 与预/后处理。
- FeatureInput.h/.cc：PointCloud/PointCloud2 特征读取，显式通道协议与消息布局验证。
- FeatureGuidance.h/.cc：可信稀疏视差锚点的局部边缘保持修正。
- Reconstruction.h/.cc：针孔/鱼眼校正、反投影、位姿缓存、通用几何工具。
- TexturedMesh.h/.cc：关键帧可见性、逐面视图选择、UV 和 OBJ/MTL/PNG 导出。
- SurfaceMesh.h/.cc：彩色索引三角网格与带 face 的 PLY 导出。
- TsdfMap.h/.cc：外部位姿给定的 TSDF 融合与表面提取。
- RawCloudWriter.h/.cc：独立逐帧世界点导出、可选全局体素滤波。
- StereoReconstructionNode.cc：配置、ROS 接口、有界缓存与工作线程。

无 PointCloudBa、SubmapMapper、StereoBaOffline 或 Ceres 依赖。
节点不订阅原始 IMU 做积分；位姿来自外部 Odometry。
launch/stereo_recon.launch.py 仅读取本包的 config_file，不读取 VIO 内部参数。
所有相机、话题、外参、匹配与 TSDF 参数集中在一份 ROS 参数 YAML。

流程：图像同步→等待采集时刻位姿→校正→匹配→可选特征约束→反投影→
世界点导出→关键帧 TSDF 融合→按配置发布与保存。
特征约束在所有深度/点云输出之前执行。

TsdfMap::ExtractMesh 提取零等值面，节点以 TSDF 快照生成 Marker TRIANGLE_LIST。

scripts/TexturedMeshViewer.py 为独立 Open3D ROS 显示节点；live 通知为 scene.json 绝对路径。
