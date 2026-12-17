# 原始多帧世界点云导出

/stereo/save_map 导出的是体素/TSDF 融合后的地图表面，不能用来取得原始多帧反投影点云。

使用 raw_cloud_export:=true 启用独立导出。每个实际处理、有匹配位姿的双目帧，对
所有有效深度像素进行反投影（固定 stride=1），然后使用采集时间戳对应的 AirSLAM
位姿，经校正相机外参变换到 map 世界坐标系。反投影后默认做全局 0.05 m 体素滤波，再追加 XYZ/RGB；
每个世界体素只保留首次观测的实际点及其颜色（不是体素质心）。跨帧重复点也会合并。
不做 TSDF，也不使用点云 BA 修正位姿。raw_cloud_voxel_size:=0 可恢复全部点导出。

    source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh
    ros2 launch airslam_recon_bringup reconstruction.launch.py \
      online:=true backend:=s2m2 point_cloud_ba:=true rviz:=false \
      raw_cloud_export:=true raw_cloud_voxel_size:=0.05 \
      raw_cloud_path:=/home/ros/rosws/airslam_recon_ws/exports/raw_world.ply

新增数据只写文件，不发布新增的原始累计点云话题。原有融合地图流程独立运行。
rviz:=false 不启动可视化。文件是 binary_little_endian PLY，每点 15 字节
（float32 XYZ + uint8 RGB），坐标单位米。父目录自动创建，首次写帧时覆盖指定文件。
每个成功追加的帧都会更新文件头的点数并 flush，因此不必等整段结束才生成文件。

回放完成且队列处理完后，可以在节点仍运行时确认写盘及点数：

    ros2 service call /stereo/save_raw_cloud std_srvs/srv/Trigger '{}'

服务返回点数、已导出帧数、坐标系和文件路径，不导出融合地图。
文件路径和开关在启动时读取。/stereo/clear_map 或时间倒退引起的重置也会清空
当前原始文件，避免混合不同初始化/回放段。更换数据段前请复制需要保留的结果。

“所有有效像素”仍经过视差有效性、校正边界、深度范围以及匹配后端的置信度/可见性
检查。没有有效位姿的帧和输入队列丢掉的帧不能导出；初始化就绪前的帧仍不处理。
请减慢 bag 回放，检查日志的 queue_drops/missing_pose，才能尽量保留全部输入帧。
导出不会受 pixel_stride、关键帧阈值、max_voxels 限制；启用体素滤波后，
磁盘按已占据世界体素增长，内存保留全局体素键索引；设为 0 时磁盘按全部点数增长。

本功能的“世界坐标”是各帧当时 AirSLAM 里程计的 map 坐标，写出后不会因后续
SLAM/点云 BA 调整而回溯重定位旧点；若需要最终优化轨迹重新拼接，应另行离线重投影。

验证：新增 C++ 测试检查重复点保留、旋转平移、二进制记录、清空和输入错误。
ROS 合成立体输入测试在 BA 开启、普通点云 pixel_stride=4、静止关键帧筛选开启时，
3 帧各 40956 个有效深度像素，导出 122868 点，逐点校验世界 XYZ 与 RGB；
并验证 clear 后的文件只包含新一段数据。
