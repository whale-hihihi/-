# 并入更大项目 —— go2_dynamic_detector 接入指南

本文面向"要把这个包塞进另一个更大的 ROS2 项目里"的开发者。假设目标项目是一个标准的 ROS2 Humble colcon 工作区。

---

## 前置条件

1. **目标项目是 ROS2 Humble** 的 colcon 工作区（`ament_python` / `ament_cmake` 均可并存）。
2. **上游已在发布 `/point_cloud2`**：通常由 `go2_ros2_sdk` 的 `go2_driver_node` 经 WebRTC 通路解码 Go2 体素地图后发布。没有这个输入，本包无数据可处理。
3. **上游点云在 `odom` 世界系**：本包假设点云帧间已空间对齐（SDK 内部已融合 odometry）。若上游发的是机体系点云，需自行加 TF 变换，本包不做补偿。

---

## 接入步骤

1. **复制包源码**到目标工作区：
   ```bash
   cp -r go2_dynamic_detector  ~/<your_ws>/src/go2_dynamic_detector
   ```
2. **构建**：
   ```bash
   cd ~/<your_ws>
   colcon build --packages-select go2_dynamic_detector
   ```
3. **source 环境**：
   ```bash
   source install/setup.bash
   ```
4. **确认上游点云在发**，且 frame 为 `odom`：
   ```bash
   ros2 topic hz /point_cloud2
   ros2 topic echo /point_cloud2 --once --field header
   ```
5. **启动**（二选一）：
   - **直接启动本包 launch**：
     ```bash
     ros2 launch go2_dynamic_detector dynamic_detector.launch.py
     ```
   - **在你已有的 launch 里 include 本包**（推荐，便于统一编排）：
     ```python
     from launch.actions import IncludeLaunchDescription
     from launch.launch_description_sources import PythonLaunchDescriptionSource
     from ament_index_python.packages import get_package_share_directory
     import os

     detector_launch = IncludeLaunchDescription(
         PythonLaunchDescriptionSource(
             os.path.join(
                 get_package_share_directory('go2_dynamic_detector'),
                 'launch', 'dynamic_detector.launch.py'
             )
         ),
         launch_arguments={'use_rviz': 'false'}.items(),
     )
     # 把 detector_launch 放进你的 LaunchDescription([...])
     ```

---

## 话题对接

| 方向 | 话题名 | 消息类型 | QoS | frame | 说明 |
|---|---|---|---|---|---|
| 输入 | `/point_cloud2` | `sensor_msgs/PointCloud2` | BEST_EFFORT / KEEP_LAST / depth=1 | odom | 由 go2_ros2_sdk 发布，字段 `x/y/z/intensity` |
| 输出 | `/dynamic_points` | `sensor_msgs/PointCloud2` | BEST_EFFORT | odom | 红色动态点 |
| 输出 | `/dynamic_clusters` | `visualization_msgs/MarkerArray` | RELIABLE | odom | 每簇一个 CUBE + TEXT 标签 |

**关键对接说明**：

- **上游话题名不同** → 改 `input_topic` 参数即可（无需改代码）。例如上游叫 `/lidar_points`：
  ```yaml
  # config/detector_params.yaml
  dynamic_detector_node:
    ros__parameters:
      input_topic: lidar_points
  ```
  或在 launch 里覆盖参数。
- **上游不在 `odom` 系** → 本包假设 `odom`。若上游是机体系（如 `base_link`），你必须自行在中间加一个 TF 变换节点（如 `tf2_sensor_msgs` 的 `point_cloud_transform`），把点云转到 `odom` 后再喂给本包，否则背景差分会失效。
- **QoS 必须匹配**：本包订阅端固定为 **BEST_EFFORT / KEEP_LAST / depth=1**，以匹配 go2_ros2_sdk 的发布策略。若上游是 RELIABLE 发布，ROS2 会因 QoS 不兼容而收不到数据——此时需要在上游侧把发布 QoS 改成 BEST_EFFORT，或自行加一层中转。

---

## 参数定制

所有可调参数集中在 [`config/detector_params.yaml`](../config/detector_params.yaml)。按场景经验值：

| 场景 | 推荐调整 |
|---|---|
| **室内、稀疏点云（Go2 默认）** | 用默认值即可 |
| **室外、更密集点云** | 调大 `voxel_size`（如 `0.10`）降体素数；调大 `static_threshold` 应对更复杂背景 |
| **要求更高召回（少漏检）** | 调小 `cluster_min_points` / `min_cluster_points` / `min_size` |
| **要求更高精度（少误报）** | 调大 `static_threshold`；收紧 `min_height/max_height` 区间 |
| **CPU 受限** | 调大 `process_every`（如 `2`～`3`）；调大 `voxel_size` |

修改 yaml 后重新 `colcon build --packages-select go2_dynamic_detector` 并 source 即可生效（yaml 通过 `data_files` 安装到 share 目录，launch 启动时加载）。

---

## 作为库复用

本包的两个核心模块可被**其他 Python 节点直接 import 复用**，无需走 ROS 话题：

- `go2_dynamic_detector.occupancy_background.OccupancyBackground`：体素占据背景模型；
- `go2_dynamic_detector.clustering.cluster_dynamic_points`：DBSCAN + 几何过滤。

示例：

```python
import numpy as np
from go2_dynamic_detector.occupancy_background import OccupancyBackground
from go2_dynamic_detector.clustering import cluster_dynamic_points

# 1) 建背景
bg = OccupancyBackground(voxel_size=0.05, static_threshold=15, warmup_frames=30)
for frame_xyz in my_stream_of_frames:           # (N,3) np.ndarray, odom 系
    bg.update(frame_xyz)
    mask = bg.dynamic_point_mask(frame_xyz)     # True = 动态点
    dyn = frame_xyz[mask]

    # 2) 聚类 + 几何过滤
    clusters = cluster_dynamic_points(
        dyn, eps=0.15, min_points=8,
        min_cluster_points=8, min_height=0.10, max_height=2.00,
        min_size=0.10, max_size=2.00,
    )
    for c in clusters:
        print(c['centroid'], c['size'], c['n_points'])
```

这样你可以在自定义节点里嵌入本算法（例如接入自己的传感器、写进离线批处理脚本、或与跟踪/规划模块紧耦合）。

---

## 排错

| 现象 | 可能原因 → 解决 |
|---|---|
| 收不到点云 / `topic hz` 无输出 | 上游 `go2_driver_node` 没起或没发 → 检查 WebRTC 连接；**QoS 不匹配** → 本包订阅为 BEST_EFFORT，上游须也是 BEST_EFFORT |
| RViz2 里什么都不显示 | Fixed Frame 没设成 `odom` → 改 Fixed Frame；或 `odom→base_link` 的 TF 缺失 → 确认 go2_ros2_sdk 在发 TF |
| RViz2 里点云显示但红色动态点不出现 | 处于预热期 → 正常，等 `warmup_frames`（默认约 3 秒）；或场景确实无动态目标 |
| 包围框闪烁/有残影 | 标记 `lifetime` 与处理频率不匹配 → 调小 `process_every` 提高更新频率；或场景动态目标移动过快 |
| CPU 占用高 | 点云过密或处理过频 → 调大 `process_every`（如 `2`）；调大 `voxel_size`（如 `0.10`） |
| 静态物体也被标红 | 背景未充分收敛 → 调大 `static_threshold` / `warmup_frames` |
| 动态目标漏检 | 过滤过严 → 调小 `cluster_min_points` / `min_cluster_points` / `min_size` |
| 启动报 `ModuleNotFoundError: open3d / numpy` | 依赖缺失 → 见下节安装 |

---

## 依赖说明

- `numpy` 与 `open3d` 通常**随 `go2_ros2_sdk` 一并安装**（SDK 自身依赖 open3d 处理点云）。一般情况下接入目标项目时无需额外操作。
- 若目标环境是干净的新工作区、缺这两个库：
  ```bash
  pip install open3d numpy==1.26.4
  ```
- 本包**不依赖** `scikit-learn`、`PCL`、`tf2_sensor_msgs`、`octomap` —— 接入时无需为这些做适配。
