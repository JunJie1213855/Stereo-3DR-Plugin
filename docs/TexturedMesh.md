# TSDF 原图纹理映射与 Open3D 显示

本功能在已经提取的 TSDF 三角网格上生成逐面 UV。
纹理采样来自保留的校正关键帧图像，不使用 TSDF 平均颜色，不改变原图分辨率。
匹配特征、深度约束、TSDF 融合流程保持原功能；纹理不修复错误几何或位姿。

## 原理

每个实际参与 TSDF 融合的关键帧保留左目校正图像、有效深度、内参和采集时刻的相机世界位姿。
对每个网格面，投影到候选关键帧，在三个顶点、三条边中点和面中心检查：
- 面朝向相机且视角不过于倾斜。
- 投影在有效图像边界内，深度有限且大于零。
- 网格光轴深度与源帧深度差满足 absolute + relative * Z 容差。

从可见候选中选投影面积大、视角更正的帧，整个面只使用这一张照片，
不平均多个视角，减少颜色拖影。UV 使用原图像素中心并转换为 OBJ 的左下原点约定。
没有可靠可见视图的三角面保留灰色材质，不拿被遮挡的照片强行贴上。
目前没有跨视角曝光补偿或接缝优化，因此不同来源面之间仍可能有亮度接缝。

## 数据和输出

重建节点发布 /stereo/textured_mesh：std_msgs/msg/String，
data 是已经完整写入的 scene.json 的绝对路径；空字符串表示清空显示。
这是本机/共享文件系统的模型资源通知，不是将全部图片塞进 DDS 消息。
显示节点和重建节点必须能访问同一目录，跨机器需共享目录或同步资源。

每次输出包含：
- model.obj：世界系顶点、UV、三角面和材质分组。
- model.mtl：每个来源关键帧的材质和相对 PNG 路径。
- texture_N.png：原始分辨率照片，mono 或 BGR 输入保存为正确 PNG 颜色。
- scene.json：完整性及几何/已贴纹理面数信息。

导出时先写临时目录，成功后原子改名，再发布通知；不会通知半写入的模型。
显示与相机控制在 Open3D 主线程；ROS 接收和模型加载在后台线程，
更新模型时保留观察视角，过期更新不会覆盖新的模型。
清空重建会清空关键帧缓存、发布空通知；新数据重新生成场景。

## 启动

单独启动显示节点：

    source /home/ros/rosws/airslam_recon_ws/scripts/setup_env.sh
    ros2 launch stereo_recon textured_viewer.launch.py

然后在另一个终端启动重建和数据源。也可由联合 launch 一起启动：

    ros2 launch airslam_recon_bringup reconstruction.launch.py config_file:=/home/ros/rosws/airslam_recon_ws/src/stereo_recon/config/euroc_airslam_features.yaml online:=true backend:=s2m2 rviz:=false viewer:=true

独立重建入口同样支持 viewer:=true：

    ros2 launch stereo_recon stereo_recon.launch.py config_file:=/绝对路径/配置.yaml viewer:=true

Open3D 需要有效的图形环境；WSL 使用 WSLg。当前本机 Open3D 0.20.0 已验证，
系统 NumPy 1.21.5 与 ROS/OpenCV 一起使用；脚本先加载系统 NumPy，再按需查找本地 Open3D。
其他机器可通过系统 python3-open3d 或兼容的 Python 环境安装。
Headless 参数仅隐藏窗口，仍需可用 OpenGL/display，不是无图形环境的软件光栅化器。

鼠标旋转/平移/缩放；R 重新适配视角。默认关闭灯光，以显示照片本身的明暗。

左上角固定显示方向小窗，X 红、Y 绿、Z 蓝，随主视角旋转；
平移和缩放不会移动小窗或改变其像素大小。
VIEW RPY [deg] 显示观察相机相对世界系的 roll/pitch/yaw，
采用 R = Rz(yaw) Ry(pitch) Rx(roll)，单位度。
这里是查看器观察角度，不是前端 VIO 的实时姿态；
观察相机采用 optical 约定（x 向右、y 向下、z 向前），
所以默认从正 Z 一侧看向原点时 roll 可能为 180 度。
俯仰达到正负 90 度时欧拉角不唯一，显示采用 roll = 0 的解。

主场景在世界原点 (0, 0, 0) 放置固定坐标轴，默认轴长 0.5 米；
模型更新、清空和观察视角变化均不会移动它。
它不跟随模型包围盒中心。R 适配视角时只考虑地图及世界坐标轴，
左上角小窗不会影响地图的包围盒。

轴长可在启动查看器时配置：

    ros2 launch stereo_recon textured_viewer.launch.py world_axis_size:=1.0

直接查看文件时也可使用 --world-axis-size 1.0，或 ROS 参数 world_axis_size。
这些是显示设置，不修改重建和导出的世界坐标。
关闭窗口只关闭显示节点，重建节点仍可继续运行。
Open3D 接口说明：https://www.open3d.org/docs/latest/tutorial/visualization/customized_visualization.html

## YAML 配置

~~~yaml
texture:
  enabled: true
  max_keyframes: 64
  min_view_cosine: 0.3
  depth_tolerance: 0.05
  relative_depth_tolerance: 0.01
  image_border: 2
  publish_period_sec: 5.0
  directory: /tmp/stereo_textured
  keep_live_snapshots: 4
~~~

- enabled 必须在重建开始前开启；旧的点云/PLY 里没有原始照片，不能恢复已经丢失的纹理。
- max_keyframes 限制图像和深度内存，超过后淘汰最旧关键帧。
  长序列中较早区域可能因此失去纹理来源，可按资源增加上限；EuRoC 每帧图像/深度约占 2MB。
- publish_period_sec 控制在线更新；仅有纹理订阅者且地图修订变化时执行。
- directory 是独立场景根目录，每次节点运行产生唯一 session 子目录。
- keep_live_snapshots 限制当前会话的实时场景目录数，删除更老的 live 目录；
  显示节点始终加载最新通知，资源已过期时保留当前画面并等待新通知。
- 导出目录 export_N 不自动删除。旧会话不自动清理，避免误删需要保留的结果。
- 纹理生成可能消耗 CPU 和磁盘，但在独立回调组中从不可变快照执行，不占用地图锁。
  核心仍会在短暂锁内复制 TSDF/缓存指针；缓存图像与深度的采集位置也需要复制。
- 细节上限仍是输入图像清晰度和位姿/几何精度；减小体素不等同于图像变清晰。

## 保存与回看

    ros2 service call /stereo/save_textured_mesh std_srvs/srv/Trigger '{}'

响应返回新建 export_N/scene.json 路径及贴纹理面数。
整个 export_N 文件夹一起复制，不能只拿 OBJ 而丢掉 MTL/PNG。
支持 OBJ 的 Open3D、MeshLab、Blender 等可读取模型；本包也可直接回看：

    ros2 run stereo_recon TexturedMeshViewer.py --manifest /完整路径/export_0/scene.json

只校验文件与纹理是否加载成功，不创建窗口：

    ros2 run stereo_recon TexturedMeshViewer.py --manifest /完整路径/scene.json --validate-only

现有 /stereo/save_mesh 仍导出带顶点颜色的 PLY，/stereo/mesh 仍是 RViz 普通三角面；
真正纹理显示使用本节的独立 Open3D 节点。

## 验证

C++ 测试覆盖 UV、半像素和垂直方向、视角选择、深度遮挡、三角面内部遮挡、
世界刚体变换、原图 PNG 无损保留、不覆盖已有场景和错误输入。
ROS 测试覆盖实时通知、晚订阅、清空、重建和显式纹理导出。
Open3D 加载测试分别检查有纹理和缺失来源材质，且用实际 OpenGL 渲染了两三角形棋盘格。
灰度图在显示时展开为 RGB，避免单通道纹理在 OpenGL 下呈红色；导出原图保持不变。
可运行 python3 test/TexturedMeshViewerTest.py 检查灰度与 RGB 纹理的通道、原图保存和角度约定。
图形环境中运行 python3 test/TexturedMeshViewerAxesSmoke.py --output /tmp/viewer_axes，
验证两种窗口尺寸下的方向小窗、旋转/平移/缩放、世界轴固定及重复适配视角。

回放工具的左右图像发布使用 SensorData/BestEffort QoS，与重建输入一致。
默认推荐先慢速回放确认 missing_pose/queue_drops；这些输入丢失无法由贴图补回。
