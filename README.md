# stereo_recon

stereo_recon 是一个独立的 ROS 2 双目稠密重建模块。它接收同步的左右相机图像、对应采集时刻的前端 VIO 位姿，以及可选的特征点深度或三维观测；内部完成针孔/鱼眼图像校正、双目匹配（SGBM、IGEV-Stereo 或 S2M2）、特征约束下的局部视差修正、深度反投影和世界坐标系 TSDF 融合；输出视差图、深度图、当前帧点云、融合表面点云及可贴原图纹理的三角网格，并支持将多帧世界点云保存为文件。话题、标定、外参、后端及融合参数均通过独立 YAML 配置。模块使用外部位姿，不执行 VIO 状态估计或 BA。

示例 demo，采用 AirSLAM + 本项目的运行可视化：

https://github.com/user-attachments/assets/b8637107-0729-4795-ae11-2692e4a3b78c

## 快速启动

所有参数放在一份 YAML 内，不读取 AirSLAM/MSCKF 的内部配置。

~~~bash
source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh

ros2 launch stereo_recon stereo_recon.launch.py \
  config_file:=/home/ros/rosws/airslam_recon_ws/src/stereo_recon/config/euroc.yaml \
  rviz:=false
~~~

运行前修改 YAML 中的图像话题、位姿话题、相机标定和模型路径。
节点不产生自己的位姿；外部 VIO 需按图像采集时间提供 nav_msgs/msg/Odometry。
真实相机设置 use_sim_time: false，bag 回放则使用 true 并播放 /clock。

| 配置 | 用途 |
|---|---|
| [stereo_recon.yaml](config/stereo_recon.yaml) | 默认完整配置，EuRoC 针孔标定、IMU 位姿、SGBM |
| [euroc.yaml](config/euroc.yaml) | EuRoC + 外部 VIO，输入世界中的 IMU 位姿 |
| [euroc_airslam.yaml](config/euroc_airslam.yaml) | 当前 AirSLAM 相机位姿与真实 S2M2 engine 的本机配置 |
| [euroc_airslam_features.yaml](config/euroc_airslam_features.yaml) | 在 AirSLAM 配置上启用稀疏世界点投影约束 |

配置中的标定是 EuRoC 示例；其他相机必须替换内参、畸变和外参。
默认不发布点云，output.publish_clouds: true 可开启。
rviz 启动参数仅控制窗口；网格由 output.publish_mesh 控制，点云由 output.publish_clouds 控制。

## YAML 模块

| 模块 | 主要参数 |
|---|---|
| input | left_topic、right_topic、pose_topic、feature_topic、pose_reference、pose_child_frame、ready_topic、队列和时间匹配 |
| frames | world、imu、left_rectified、right_rectified |
| camera.left/right | model、resolution、intrinsics、distortion_model、distortion_coeffs |
| extrinsics | T_right_left、T_imu_left；自定义位姿帧还需 T_imu_pose |
| stereo | backend、opencv_threads、sgbm/igev/s2m2 各自参数 |
| features | enabled、消息类型、坐标模式、通道名称、时间容差和视差修正参数 |
| depth | min、max，单位米 |
| tsdf | voxel_size、truncation_distance、max/min_weight、max_voxels、integration_stride、关键帧位移/转角 |
| output | publish_images、publish_clouds、publish_mesh、pixel_stride、地图发布周期、保存路径、点云导出与体素尺寸 |
| texture | enabled、max_keyframes、可见性容差、publish_period_sec、directory、keep_live_snapshots |

ROS 参数名按层级展开，例如 input.feature_topic、stereo.s2m2.engine_path。
图像尺寸不得隐式缩放，模型输入不足以容纳图像时会报错。

## 位姿、外参与同步

T_a_b 将 b 坐标变换到 a 坐标，4x4 矩阵使用按行排列的 16 个浮点数，平移单位米。

- extrinsics.T_right_left：原始左相机 → 原始右相机。
- extrinsics.T_imu_left：原始左相机 → IMU。
- input.pose_reference: imu：输入 T_world_imu，默认方式。
- left_camera：输入原始左相机位姿；left_rectified_camera：输入本包校正左相机位姿。
- custom：输入其他刚性安装的位姿帧，配置 T_imu_pose（该位姿帧 → IMU）。
- input.pose_child_frame 必须与 Odometry.child_frame_id 相同，frames.world 与 header.frame_id 相同。

世界点 = T_world_imu × T_imu_left × 逆左目校正旋转 × 校正左相机点。
只有位置与姿态用于重建；不是对 sensor_msgs/Imu 的加速度/角速度直接积分。

左右图像严格时间同步。位姿和特征分别使用有界时间戳缓存，按采集时间匹配，
不把推理结束时的最新状态套给旧图像，不对位姿外推。
可设置 pose_tolerance_sec、pose_wait_sec、features.tolerance_sec 和 features.wait_sec。
没有位姿时仍可输出相机视差/深度，但不会进入世界地图。
时间倒退和清空服务会重置位姿、特征缓存、地图及导出文件。

## 相机模型

- 针孔：model: pinhole，distortion_model: radtan 或 plumb_bob，畸变数组 4/5/8 项。
- 鱼眼：model: fisheye，distortion_model: equidistant，畸变数组为四项 k1/k2/k3/k4。
- intrinsics 均为 [fx, fy, cx, cy]，resolution 为 [width, height]。
- 一组双目使用同类畸变模型；混合模型会在启动时明确报错。

针孔和鱼眼分别通过 OpenCV 对应接口去畸变、双目校正，再进入共同的针孔匹配空间。
保留逆校正旋转；原始像素特征和三维特征也使用相同的校正几何。

## 匹配后端

所有匹配实现集中在 [StereoMatch.h](include/StereoMatch.h) /
[StereoMatch.cc](src/StereoMatch.cc)，采用 CRTP 后端和 std::variant 运行时选择。

| stereo.backend | 参数组 | 实现 |
|---|---|---|
| sgbm | stereo.sgbm | CPU SGBM，无需模型 |
| igev / igev-stereo | stereo.igev | TensorRT IGEV-Stereo |
| s2m2 | stereo.s2m2 | TensorRT S2M2，S/M/L 通过 engine_path 选择 |

输出为原图分辨率 CV_32FC1 左视差 d=u_left-u_right，单位像素，无效值 NaN。
各后端独立配置 engine、张量名称、输入尺寸、padding 和设备；S2M2 还可配置可见性/置信度阈值。
模型内已有的归一化不会重复执行，输入按 engine 的 UINT8/FP16/FP32 类型转换。
CPU-only 构建仅支持 SGBM。

## VIO 特征约束

在 YAML 中配置：

~~~yaml
input:
  feature_topic: /vio/features
features:
  enabled: true
  message_type: point_cloud
  mode: rectified_uv_depth
  frame_id: cam0_rect_optical_frame
  tolerance_sec: 0.001
  wait_sec: 0.02
  required: false
  channels:
    u: u
    v: v
    depth: depth
    disparity: disparity
    confidence: confidence
~~~

支持 sensor_msgs/msg/PointCloud 的 channels，以及 PointCloud2 的同名 FLOAT32 字段。
channel 长度必须与 points 一致。消息 header.stamp 为观测时间，
header.frame_id 必须与 features.frame_id 一致。
PointCloud2 当前要求小端、单值 FLOAT32 字段；支持 organized cloud 的行步长。
具体字段协议与示例见 [FeatureConstraints.md](docs/FeatureConstraints.md)。

| features.mode | 输入约束 |
|---|---|
| rectified_uv_depth | 校正左图的 u/v 和米制光轴 depth 通道 |
| rectified_uv_disparity | 校正左图 u/v/disparity 通道 |
| raw_uv_depth | 原始左图 u/v 与原始左相机光轴 depth，按相机模型去畸变并校正 |
| left_camera_points | points.xyz 为原始左相机系三维点 |
| imu_points | points.xyz 为 IMU 系三维点，frame_id 必须等于 frames.imu |
| world_points | points.xyz 为世界系三维点，frame_id 必须等于 frames.world |
| uv_only | 仅二维观测，不推断深度，不修改视差 |

三维点模式使用真正的米制 XYZ，不能把 VINS 的归一化 [x,y,1] 当作三维地图点。
像素模式不从 points.z 猜测深度，必须提供显式 depth/disparity 通道。
confidence 可缺省，默认 1，含义是该特征深度约束可靠；无法确认质量时应由前端提供真实置信度。

约束执行在匹配之后、反投影和 TSDF 之前，修正后的视差用于全部深度与点云输出。
首先检查时间、坐标系、深度范围、置信度、左右有效区域以及与稠密视差的一致性；
再做受 max_correction 限制的局部残差修正，空间、颜色及视差边缘共同限制传播。
同一像素出现冲突深度会拒绝该约束，不任意覆盖。

默认只修正已有有效视差。fill_invalid: true 时仅填补有可靠稀疏观测的那个像素，
不会把一个深度扩展成整片平面。required: false 时缺失/过期特征回退到原始匹配；
true 时缺失匹配消息会跳过该帧。可查看 /stereo/status 中 accepted/rejected/corrected/filled 计数。
这些是保守的局部后处理约束，不是 BA，也不保证整个场景精度一定提高。

## TSDF 与保存

TSDF 在外部位姿给定的世界系中融合，不修正位姿，不产生 stereo_map 优化坐标系。
关键帧阈值只控制地图融合；世界点云导出不受关键帧筛选约束。
容量耗尽后仍更新已有体素，新体素会被跳过并给出日志。

~~~bash
ros2 service call /stereo/save_mesh std_srvs/srv/Trigger '{}'
ros2 service call /stereo/save_map std_srvs/srv/Trigger '{}'
ros2 service call /stereo/save_raw_cloud std_srvs/srv/Trigger '{}'
ros2 service call /stereo/clear_map std_srvs/srv/Trigger '{}'
~~~

- output.map_path：TSDF 表面，ASCII PCD/PLY；父目录需预先存在，可运行时 ros2 param set 修改。
- output.export_cloud: true：逐处理帧反投影点云，binary PLY，写到 output.cloud_path。
- output.cloud_voxel_size: 0.05：世界系全局 5cm 体素，每格保留首个实际点/RGB；0 保留全部点。
- 世界点云每帧刷新文件头，save_raw_cloud 确认写盘和点数，不必等结束才生成文件。
- 首帧覆盖 cloud_path；清空或时间倒退也会清空导出文件，需保留结果时先复制。
- 文件使用各帧当时的外部位姿；不回溯重定位旧点。

默认关闭点云发布，文件导出可独立工作。输出仍保留 /stereo/disparity、
/stereo/depth、/stereo/points、/stereo/points_world、/stereo/map；
新增 /stereo/status；/stereo/mesh 发布 TSDF 三角网格。优化轨迹、BA 状态和 save_trajectory 已移除。

## AirSLAM + EuRoC

AirSLAM 联合入口在另一个包中，重建包本身不依赖 AirSLAM。
当前本机可直接运行启用可选稀疏约束的配置：

~~~bash
source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh

ros2 launch airslam_recon_bringup reconstruction.launch.py \
  config_file:=/home/ros/rosws/airslam_recon_ws/src/stereo_recon/config/euroc_airslam_features.yaml \
  online:=true rviz:=false

# 另一个终端 source 同样环境后：
ros2 bag play /home/ros/datasets/SLAM/V1_01_easy \
  --clock --rate 0.1 --topics /imu0 /cam0/image_raw /cam1/image_raw
~~~

等待模型加载完成再播放。ready_topic 使重建等待 IMU 初始化；
初始化依赖输入，不能等待 ready=true 才播放数据。
AirSLAM 的 /AirSLAM/map 为稀疏世界点云；它只在部分帧发布，
缺失时按 optional 策略回退。它不等价于每帧可见且带不确定度的成熟特征深度，
因此配置采用小范围、弱修正；更推荐前端发送当前帧可靠的三维/双目观测。
要关闭约束使用 euroc_airslam.yaml 或 features.enabled: false。

## 构建与验证

~~~bash
source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh
cd /home/ros/rosws/airslam_recon_ws

CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --packages-select stereo_recon \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
  -DSTEREO_RECON_ENABLE_TENSORRT=ON \
  -DTensorRT_ROOT=/home/ros/lib/TensorRT-11.3.0.99 \
  -DCUDA_ROOT=/usr/local/cuda-12.1
~~~

设置 STEREO_RECON_ENABLE_TENSORRT=OFF 可构建 CPU 版本。
直接依赖 ROS 2、Eigen、OpenCV、Threads；无 Ceres、yaml-cpp 和 VIO 源码依赖。
launch 仅使用 Python YAML 读取配置。

~~~bash
source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh
cd /home/ros/rosws/airslam_recon_ws/src/stereo_recon
python3 scripts/check_cpp_style.py
ctest --test-dir /home/ros/rosws/airslam_recon_ws/build/stereo_recon --output-on-failure
~~~

四个 GPU 接口测试需设置 STEREO_RECON_TRT_SMOKE_DIR 指向测试 engine，否则会跳过。
代码保持扁平 include/*.h 和 src/*.cc、UpperCamelCase 文件名与 Google C++ 格式。
模块说明见 [CodeLayout.md](docs/CodeLayout.md)。

## TSDF 网格显示和导出

默认 output.publish_mesh: true，以 2 秒周期按需提取并发布 /stereo/mesh
（Marker / TRIANGLE_LIST），与 output.publish_clouds 独立。
RViz 默认显示 TSDF Surface Mesh，稠密/稀疏点线叠加可手工开启。
网格从 TSDF 提取，共享彩色顶点与索引三角面；不对未知区域封口。

output.mesh_path 指定带面片的 PLY 路径，调用 /stereo/save_mesh 保存。
/stereo/save_map 仍保存表面点云，不会因开启网格而改变含义。
独立 YAML 中配置即可；联合 launch 另提供 publish_mesh 和 save_mesh_path 覆盖。
详细步骤见 [TsdfMesh.md](docs/TsdfMesh.md)。

## 原图纹理与独立 Open3D 查看器

texture.enabled 默认 true，保留参与融合的校正图像和相机位姿，
以深度可见性与视角选择为网格面生成 UV，导出 OBJ + MTL + 原分辨率 PNG。
图像不会被体素颜色平均；未观测或不可靠的面保留普通灰色材质。

重建 launch 增加 viewer:=true 可同时启动 Open3D 窗口，不需要 RViz；
也可单独执行 ros2 launch stereo_recon textured_viewer.launch.py。
显示节点订阅 /stereo/textured_mesh 的场景文件通知，需与重建共享文件系统。
鼠标操作观察模型，R 适配视角，实时更新保留相机视角。
左上角方向小窗展示观察视角的 XYZ 轴和 R/P/Y 角度；主场景显示固定在世界原点的坐标轴。
默认世界轴长 0.5 米，独立启动查看器可通过 world_axis_size 调整。

/stereo/save_textured_mesh 保存完整可移动场景目录；
/stereo/save_mesh 仍保存普通 PLY。配置、安装及限制见
[TexturedMesh.md](docs/TexturedMesh.md)。
