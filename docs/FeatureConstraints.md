# VIO 特征消息与约束

## PointCloud 协议

消息：sensor_msgs/msg/PointCloud。
header.stamp 是观测图像的采集时间；frame_id 按 YAML 精确检查。
points 的元素个数定义观测数量，channels 每个数组必须同样长。

以 rectified_uv_depth 为例：
- points 可以填占位 XYZ；该模式不读取 XYZ。
- channel u/v：校正左图像素坐标，float。
- channel depth：左校正相机光轴 Z，米。
- channel confidence：可选 0..1，默认 1。
- channel 名称可通过 features.channels 修改。

world_points / left_camera_points / imu_points 模式读取 points.xyz，
confidence 通道可选，不读取 u/v/depth。需提供真正三维点。
VINS 的 normalized x/y/z=1 不表示米制深度，不能使用这些模式。

## PointCloud2 协议

同名字段使用 FLOAT32、count=1，小端。支持 width/height/row_step；
字段缺失不隐式猜测，像素模式无 depth/disparity 时不产生约束。
非法字段偏移、长度、重复名称或超出 max_points 的消息整体拒绝。

## 可用坐标模式

rectified_uv_depth、rectified_uv_disparity、raw_uv_depth、
left_camera_points、world_points、imu_points、uv_only。
raw_uv_depth 的 depth 是去畸变前相机轴向 Z，而非欧氏距离；
重建内部会进行镜头去畸变和左目校正。
world_points 使用对应图像采集时刻的外部位姿投影。
全部点需在左右图有效视场和 depth.min/max 范围内。

## 保守修正规则

每个可信锚点提供校正左图的 (u,v,disparity)。
若原视差与稀疏深度冲突超过 max_residual，拒绝此点；
否则计算 residual=anchor_disparity-dense_disparity，
限制到 +/-max_correction，在 radius 像素内按空间、灰度和置信度权重传播。
邻域视差差异超过 edge_threshold 或颜色差异过大时停止传播。
修正量再乘 strength（0..1）。多个锚点按权重组合，同像素深度冲突直接拒绝。
只影响局部，不能替代全局稠密深度优化或模型训练。

fill_invalid 默认 false；开启后只填补恰有稀疏观测的那个无效像素。
没有可靠深度的 uv_only 模式不修改视差。低置信度、NaN、相机后方点被拒绝。
required=false 时没收到该时间戳的有效消息就继续普通重建；
required=true 时缺失消息跳过整帧。缺失字段导致零锚点，但不等同于消息缺失。

## 诊断

/stereo/status 输出 features_accepted、rejected、corrected、filled、
missing_features、processed、queue_drops、missing_pose。
accepted/rejected 是投影成有效候选后执行局部一致性检查的统计，
几何投影阶段淘汰的点不计入 rejected。没有特征时 accepted=0 是正常情况。

## 验证

合成立体图中基准视差 8px，可信锚点为 9px；
强度 1、radius=0 时发布视差变为 9px，深度由 fx*b/8 变为 fx*b/9。
PointCloud、PointCloud2、世界点投影均已通过 ROS 联调；
过期、错误 frame、缺失约束回退到 8px。
测试还验证 IMU 位姿和非单位相机外参下的世界点云坐标。
