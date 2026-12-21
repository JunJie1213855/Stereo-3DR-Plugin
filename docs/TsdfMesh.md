# TSDF 三角网格

TsdfMap::ExtractMesh 使用 Marching Tetrahedra 提取零等值面：
每个体素单元按相同对角线分为六个四面体，通过 TSDF 符号变化插值交点，
跨单元共用顶点索引，按正 TSDF（自由空间）方向排列三角面，插值 RGB。
八个角点必须全部存在且达到 tsdf.min_weight；未观测区域不补面。
输出可能有孔洞，不是自动封闭的实体。

## 输出与配置

- /stereo/mesh：visualization_msgs/msg/Marker，TRIANGLE_LIST，世界坐标系。
- /stereo/save_mesh：std_srvs/srv/Trigger，导出包含 vertex 和 face 的 ASCII PLY。
- output.publish_mesh：是否发布网格，默认 true，与 publish_clouds 独立。
- output.mesh_publish_period_sec：默认 2 秒，仅地图变化且有订阅者时提取/发布。
- output.mesh_path：保存路径，默认 /tmp/stereo_mesh.ply，支持运行时修改。
- mesh_path 父目录需存在。无有效三角面时服务返回失败，不写空文件。

在地图锁内复制 TSDF 快照，耗时的网格提取与写文件在锁外进行。
网格定时器使用独立回调组，不占用图像/位姿回调组。
显示与保存共享有效缓存；融合更新后缓存失效。
清空地图或时间倒退会清除缓存并发布 DELETE，避免旧网格残留。

    ros2 param set /stereo_reconstruction output.mesh_path /tmp/reconstruction_mesh.ply
    ros2 service call /stereo/save_mesh std_srvs/srv/Trigger '{}'

save_map 继续导出表面点云，save_raw_cloud 继续保存逐帧反投影点。
网格直接从 TSDF 场提取，不是对导出的点云重新三角化。

## AirSLAM 联合启动

    source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh
    ros2 launch airslam_recon_bringup reconstruction.launch.py config_file:=/home/ros/rosws/airslam_recon_ws/src/stereo_recon/config/euroc_airslam_features.yaml online:=true backend:=s2m2 rviz:=true publish_mesh:=true publish_clouds:=false save_mesh_path:=/tmp/reconstruction_mesh.ply

另一个同环境终端播放 EuRoC bag，待 IMU 初始化后开始融合。
RViz 默认 TSDF Surface Mesh：Marker、/stereo/mesh、Reliable、Transient Local；
Fixed Frame 为 map。稠密点云及稀疏点/线覆盖默认关闭，仍可手工开启。
晚加入的 RViz 可接收最后一帧网格。

## 分辨率与代价

tsdf.voxel_size（默认 0.05m）决定几何分辨率；
output.cloud_voxel_size 只影响独立点云导出，不影响网格。
更小的 TSDF 体素需要更多内存、体素容量和提取时间。
快照复制仍需短暂加锁；网格消息和快照有额外内存开销。
缺失深度、容量限制、低观测权重、位姿/外参误差仍会造成缺面或重影。
