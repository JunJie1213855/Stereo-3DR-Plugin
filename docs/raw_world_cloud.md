# 世界点云导出

在同一配置 YAML 的 output 中启用 export_cloud: true，
设置 cloud_path: /绝对路径/world.ply、cloud_voxel_size: 0.05。
0 关闭体素滤波，保留所有已处理帧的有效像素反投影结果；
默认 5cm 全局体素保留第一个实际点及 RGB，不进行 TSDF 表面提取。

导出使用特征约束后的视差、对应采集时间的外部位姿和相机外参；
不受关键帧阈值、pixel_stride 或 TSDF 容量限制。无位姿帧不导出。
每帧写入 binary little-endian PLY，刷新点数。
/stereo/save_raw_cloud（Trigger）确认当前点数、帧数和路径。
output.publish_clouds 可保持 false，不需要在线显示。

父目录自动创建；首帧覆盖目标文件，清空地图或时间倒退重置也清空文件。
output.map_path 与 /stereo/save_map 另行保存 TSDF 融合表面（ASCII PCD/PLY）。
