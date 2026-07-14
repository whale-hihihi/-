> 本包现已作为「LiDAR 入侵检测流水线」的**前端**集成进本项目:输出话题 `/dynamic_points`(PointCloud2,odom 系)由后端 `go2_lidar_intrusion` 订阅,做跟踪+围栏+告警。下方为原始说明。

# go2_dynamic_detector —— 基于 WebRTC 点云流的实时动态目标检测

一个 ROS2 Humble（`ament_python`）包，订阅 Unitree Go2 EDU 机器狗的 LiDAR 点云流，用"体素占据背景差分 + DBSCAN 聚类 + 几何过滤"的轻量几何方法实时检测场景中的动态目标（行走的人、移动的物体等），并把结果以红色点云和红色半透明包围框的形式发布到 RViz2 可视化。

---

## 功能概述

- **输入**：来自 `go2_ros2_sdk`（`go2_driver_node`）经 WebRTC 通路解码后发布的 `/point_cloud2` 点云，已在 `odom` 世界坐标系下（SDK 内部已做自运动补偿）。
- **输出**：
  - `/dynamic_points`：动态点的红色 `PointCloud2`；
  - `/dynamic_clusters`：每个动态目标一个红色半透明 CUBE 包围框 + `moving #N (Mpts)` 文字标签的 `MarkerArray`。
- **典型场景**：室内 + Go2 EDU + go2_ros2_sdk WebRTC 点流通路，机器人原地或低速运动，前方有人员/物体活动。算法轻量、可解释、边缘算力可实时运行。

---

## 文件树

```text
go2_dynamic_detector/
├── package.xml                            # ROS2 包描述与依赖声明
├── setup.py                               # ament_python 安装脚本，注册入口点 dynamic_detector_node
├── setup.cfg                              # 脚本安装路径配置
├── resource/go2_dynamic_detector          # ament 索引标记文件（空文件）
├── README.md                              # 本文档
├── docs/
│   ├── ALGORITHM.md                       # 算法原理详解（答辩/评委参考）
│   └── INTEGRATION.md                     # 并入更大 ROS2 项目的接入指南
├── go2_dynamic_detector/
│   ├── __init__.py                        # Python 包初始化
│   ├── dynamic_detector_node.py           # 主节点：订阅点云、调背景模型、聚类、发布结果
│   ├── occupancy_background.py            # 体素占据静态背景模型（key→计数字典）
│   └── clustering.py                      # DBSCAN 聚类 + 高度/尺寸/点数几何过滤
├── launch/
│   └── dynamic_detector.launch.py         # 启动节点 + 可选 RViz2，加载 detector_params.yaml
└── config/
    ├── detector_params.yaml               # 节点全部参数与默认值
    └── dynamic.rviz                       # RViz2 预设（Fixed Frame=odom 等）
```

---

## 依赖

- **ROS2**：Humble（构建工具 `ament_python`）。
- **ROS 标准包**：`rclpy`、`sensor_msgs`、`sensor_msgs_py`、`visualization_msgs`、`geometry_msgs`、`std_msgs`。
- **Python 库**：`numpy`（实测 1.26.4）、`open3d`。这两个库随 `go2_ros2_sdk` 一并安装，无需额外准备。
- **本包不需要**：`scikit-learn`、`PCL`、`tf2_sensor_msgs`、`octomap` —— 全程只依赖 numpy + open3d + ROS 标准消息。

---

## 构建与运行

把本目录放进你的 colcon 工作区 `src/` 下：

```bash
# 例如：~/ros2_ws/src/go2_dynamic_detector
cd ~/ros2_ws
colcon build --packages-select go2_dynamic_detector
source install/setup.bash

# 前提：go2_driver_node 已在发布 /point_cloud2
#（见 go2_ros2_sdk 的 start_webrtc.sh / webrtc.launch.py）
ros2 launch go2_dynamic_detector dynamic_detector.launch.py
```

如果不需要 RViz2，可加 `use_rviz:=false`：

```bash
ros2 launch go2_dynamic_detector dynamic_detector.launch.py use_rviz:=false
```

---

## 话题与参数

### 话题

| 方向 | 话题名 | 消息类型 | QoS | frame | 说明 |
|---|---|---|---|---|---|
| 输入 | `/point_cloud2` | `sensor_msgs/PointCloud2` | BEST_EFFORT / KEEP_LAST / depth=1 | odom | 字段 `x/y/z/intensity`，由 go2_ros2_sdk 发布 |
| 输出 | `/dynamic_points` | `sensor_msgs/PointCloud2` | BEST_EFFORT | odom | 动态点，`rgb` 字段填充为红色 |
| 输出 | `/dynamic_clusters` | `visualization_msgs/MarkerArray` | RELIABLE | odom | 每个簇一个 CUBE 包围框 + TEXT_VIEW_FACING 标签 |

### 参数（默认值见 `config/detector_params.yaml`）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `voxel_size` | `0.05` | 体素边长（m），越小分辨率越高但体素更多 |
| `warmup_frames` | `30` | 预热帧数（约 3 秒），只建背景、不判动态，避免冷启动误报 |
| `static_threshold` | `15` | 体素被占据累计 ≥ 该值视为静态背景 |
| `cluster_eps` | `0.15` | DBSCAN 邻域半径（m） |
| `cluster_min_points` | `8` | DBSCAN 核心点最小邻居数（控制抗噪） |
| `min_cluster_points` | `8` | 几何过滤后簇的最少点数 |
| `min_height` | `0.10` | 簇最高点 Z 下限（m），过滤地面溅点 |
| `max_height` | `2.00` | 簇最低点 Z 上限（m），过滤天花板/飞点 |
| `min_size` | `0.10` | 包围盒对角线最小值（m） |
| `max_size` | `2.00` | 包围盒对角线最大值（m） |
| `process_every` | `1` | 每 N 帧处理一次（>1 可降 CPU） |
| `input_topic` | `point_cloud2` | 输入点云话题名（不含 `/` 前缀亦可） |
| `dynamic_points_topic` | `dynamic_points` | 动态点输出话题名 |
| `dynamic_clusters_topic` | `dynamic_clusters` | 簇标记输出话题名 |

---

## 预期表现

在 RViz2 中（建议 Fixed Frame 设为 `odom`）：

- 静态环境（墙、地、家具）按高度以彩虹色稳定显示；
- 当有人或物体移动时，移动部分会变成**红色点云**，并被**红色半透明包围框** + `moving #N (Mpts)` 文字标签框出；
- **机器人原地静止、人在前方走动**时检测最稳定、最干净；
- 启动后的前 `warmup_frames` 帧（默认约 3 秒）为预热期，不输出任何动态结果，这是正常现象。

---

## 常用调参

- **检测太灵敏（静态物体也被标红）** → 调大 `static_threshold`，让背景"更难"被判定完成。
- **动态目标漏检** → 调小 `cluster_min_points` / `min_cluster_points`，或调大 `cluster_eps`。
- **CPU 吃紧** → 调大 `process_every`（如 `2` = 每两帧处理一次），或调大 `voxel_size`。
- **小目标（如手部、宠物）被滤掉** → 调小 `min_size` / `min_cluster_points`。
- **包围框闪烁/残影** → 略调大标记 `lifetime`（需改代码），或调小 `process_every` 提高更新频率。

---

## 更多文档

- **算法原理**：见 [`docs/ALGORITHM.md`](docs/ALGORITHM.md) —— 含任务定义、系统位置、各步骤对应代码、相关工作对比、局限性。
- **并入更大项目**：见 [`docs/INTEGRATION.md`](docs/INTEGRATION.md) —— 含前置条件、接入步骤、话题对接、参数定制、作为库复用、排错表。
