# 代码阅读顺序

先看 [CodeLayout.md](CodeLayout.md)，再阅读 src/StereoReconstructionNode.cc 的
LoadParameters、CreateRectifier、CreateMatcher、LoadFeatures、ProcessFrame。
配置格式见 [README](../README.md)，约束协议见 [FeatureConstraints.md](FeatureConstraints.md)。

图像回调只排队；深度推理和融合在工作线程。
位姿和特征消息异步接收，在有界缓存中按图像时间戳匹配。
state_mutex 保护队列与缓存，map_mutex 保护地图，raw_cloud_mutex 保护磁盘写入。
重置时递增 generation，旧任务不能向新地图写入；统一锁顺序 state→map。
地图保存先取得快照，再在锁外写文件。
