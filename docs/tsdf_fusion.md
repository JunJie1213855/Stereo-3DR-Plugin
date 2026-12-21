# TSDF 融合

tsdf 参数包含 voxel_size（米）、truncation_distance（米）、max_weight、
min_weight、max_voxels、integration_stride、keyframe_translation 和
keyframe_rotation_deg。全部放在同一个 config_file 中。

TsdfMap 使用给定世界位姿进行稀疏 projective optical-Z TSDF 融合，
提取相邻已观测体素的零交叉表面；地图点不同于原始多帧反投影点。
相机位姿由 T_world_imu × T_imu_left × 逆校正旋转得到。
深度先经过可选 VIO 特征约束与有效性检查，再进入 TSDF。

关键帧阈值控制融合频率。integration_stride 控制分配射线密度；
体素融合从有效深度图取样，不受 output.pixel_stride 影响。
达到 max_voxels 后只更新已有体素并报告容量限制。
模型不包含位姿优化或 BA；支持三角网格提取，见 [TsdfMesh.md](TsdfMesh.md)。

/stereo/save_map（std_srvs/srv/Trigger）保存到 output.map_path，
支持 ASCII PCD/PLY；父目录需存在，可运行时设置该参数。
/stereo/clear_map 清除地图、缓存和独立点云导出状态。
output.publish_clouds: false 时 TSDF 仍融合和保存，只关闭点云发布。
