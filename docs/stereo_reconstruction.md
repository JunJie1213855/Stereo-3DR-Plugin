# 独立双目重建

当前入口为 launch/stereo_recon.launch.py，仅接受 config_file 和 rviz。
全部话题、镜头、外参、匹配、特征约束和 TSDF 参数在同一 ROS 参数 YAML 中。
旧 calibration_file、vio_params_file、backend launch 覆盖及 BA 参数已移除。

请阅读 [README](../README.md) 中的完整配置和运行示例，
以及 [FeatureConstraints.md](FeatureConstraints.md) 的特征消息协议。
参数示例见 config/stereo_recon.yaml、euroc.yaml、euroc_airslam.yaml、
euroc_airslam_features.yaml。

节点订阅 Image 左右图、Odometry 外部位姿、可选 PointCloud/PointCloud2 特征。
不启动 VIO，不积分原始 IMU，不包含 BA。
SGBM、IGEV-Stereo 和 S2M2 的配置分别在 stereo.sgbm/igev/s2m2。
特征约束处理后的视差用于深度、独立点云与 TSDF；默认允许无特征回退。

世界系由外部位姿决定；框架不优化轨迹，不另建 stereo_map。
模型文件需与本机 TensorRT/GPU 兼容；CPU 构建只支持 SGBM。
