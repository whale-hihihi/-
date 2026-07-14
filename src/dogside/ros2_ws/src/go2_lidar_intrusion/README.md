# go2_lidar_intrusion — LiDAR 防区入侵检测

补足"相机有死角"的盲区：用 360° LiDAR 检测进入防区的动目标，命中电子围栏即告警并在前端地图标点。

- **LiDAR = 感知"有没有人"**（360°、不依赖光照）→ 触发
- 相机（四模态）= 判断"是谁" → 识别

二者互补，LiDAR **不**并入身份融合分（`S_Total`），是独立的入侵触发层。

## 架构（与 dds_web_bridge 并存）

```
Go2 ──以太网/CycloneDDS──► dds_web_bridge（不动，遥测+控制）
   └──Wi-Fi/WebRTC──────► go2_ros2_sdk（只读，发布 odom 帧 point_cloud2）
                                    │
                          go2_lidar_intrusion（本包）
                          高度带过滤→栅格聚类→跟踪→围栏判定
                                    │ ws: detection(带 position)
                                    ▼
                          comm_server → ai_server → 前端 MapPanel
```

> 为什么是 WebRTC 不是 CycloneDDS：已核对 go2_ros2_sdk 源码，其 CycloneDDS 的 LiDAR 回调
> 是空 `pass`（issue #198 未修），只有 WebRTC 路径真正发布点云。详见仓库根 plan 文件。

## 端到端流水线（与 go2_dynamic_detector 联动）

把背景差分（前端）与跟踪/围栏/告警（本后端）串成一条管线：

```
go2_ros2_sdk /point_cloud2 (odom 帧原始点云)
        │
        ▼
go2_dynamic_detector  ── 背景占用差分 + DBSCAN
        │ /dynamic_points (已相减的稀疏动点，仍是 odom 帧 PointCloud2)
        ▼
go2_lidar_intrusion（本包）  ── 跟踪 + 围栏判定 + 边沿触发
        │ ws: detection(带 position)
        ▼
comm_server → ai_server → 前端 MapPanel
```

- **默认订阅 `/dynamic_points`**：本节点 `--topic` 默认值已是 `dynamic_points`，直接消费前端输出。若前端未运行，可 `--topic point_cloud2` 回退直连 go2_ros2_sdk 原始点云（此时无背景差分，地面/植被等静态结构会参与聚类，误报显著增多）。
- **依赖**：流水线依赖前端的 `open3d` + `numpy`；本后端自身只用 `numpy`。
- **调参提示**：后端吃的是已背景相减的稀疏动点（点数远少于原始点云），真机上 `--min-pts`/`--cell` 可能要调小（默认 8/0.15 是按原始点云标定的）；前端 `warmup_frames`（默认 ~30 帧）期间不发动态点，后端自然无目标，属正常现象。
- **启动**（一条命令起前后端）：
  ```bash
  ros2 launch go2_lidar_intrusion intrusion_pipeline.launch.py dog_id:=go2-001
  ```
  可用 launch arg 覆盖 `dog_id` / `comm_url` / `fence_path`；`use_rviz:=true` 额外起一个 rviz2 并加载前端 `dynamic.rviz` 预设（默认 false）。

## 依赖

- ROS2（humble/iron；测试机 Python 3.11）
- `sensor_msgs_py`（点云解析）、`websockets`、`numpy`
- go2_ros2_sdk（WebRTC 模式提供 `point_cloud2`）

## 阶段 0：先跑通 go2_ros2_sdk（WebRTC，只读）

1. 狗切 Wi‑Fi 模式；移动 App → Device → Data → STA Network 抄 wlan0 IP；**连接前关掉手机 App**。
2. 本机加入狗的 Wi‑Fi 网段（bridge 宿主留以太网，可同一台双网卡）。
3. 最小化启动 SDK（关掉一切非必要节点）：
   ```bash
   export CONN_TYPE=webrtc ROBOT_IP=<wifi_ip>
   ros2 launch go2_robot_sdk robot.launch.py \
       rviz2:=false nav2:=false slam:=false foxglove:=false joystick:=false teleop:=false
   ```
4. 验收：`ros2 topic hz /point_cloud2` ≈ 7Hz；rviz 见 odom 帧点云。
   - **连不上**：多半是固件——WebRTC 握手 v1.1.8+ 变更，社区有 v1.1.14/v1.1.15 连不上 issue。先查固件版本。
   - multi 模式话题带前缀：若 `ros2 topic list` 见的是 `robot0/point_cloud2`，运行本节点时加 `--topic robot0/point_cloud2`。

## 阶段 1：构建并运行本节点

```bash
cd src/dogside/ros2_ws
colcon build --packages-select go2_lidar_intrusion
source install/setup.bash
ros2 run go2_lidar_intrusion intrusion_detector \
    --comm-url ws://127.0.0.1:8001 \
    --dog-id go2-001 \
    --fence-path src/dogside/multimodal_auth/data/fences \
    --topic dynamic_points
```

`--fence-path` 指向围栏 GeoJSON 目录或文件；省略则无围栏（不告警，仅调试）。

## 围栏 GeoJSON 格式（与 multimodal_auth 一致）

```json
{
  "fences": [
    {
      "name": "机房禁区",
      "level": "forbidden",
      "polygon": [[-3,-3],[3,-3],[3,3],[-3,3]],
      "enabled": true
    },
    { "name": "缓冲带", "level": "restricted", "polygon": [[3,-3],[6,-3],[6,3],[3,3]] }
  ]
}
```

- `level`：`forbidden`（最严）/ `restricted` / `safe`（不告警）。多边形为**机器狗世界坐标（米）**，与 SDK 的 odom 帧一致。
- 同一坐标系：SDK 发布的点云已在 odom（世界）帧，聚类质心直接喂 `point_in_polygon`，无需变换。

## 告警链路（后端零改动）

1. 本节点注册为 `<dog_id>-lidar`（**不能**用裸 `dog_id`，否则会顶掉 dds_web_bridge 的连接、指令送不到狗）。
2. 入侵出现/消失时（边沿触发）发 `detection`，`class_label="person"`，`confidence` 默认 0.85（×0.7=0.595→HIGH）。
3. comm_server 收到 `detection` → 调 ai_server 分类（person→INTRUSION）→ HIGH/CRITICAL 自动广播 `alert` + Mongo 落档。
4. 前端 `MapPanel` 读 `ws.detections` 中带 `position` 的项画红圈十字标记；空 detection 列表清空标记。

> dog_id 后缀：comm_server 用注册 client_id 覆盖 `msg.dog_id`，故 Mongo/Redis 键为 `<dog_id>-lidar`（与 mock_detector 的 `<dog_id>-detector` 同惯例）。前端按 position 画点不受影响。

## 主要参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--z-min/--z-max` | 0.3 / 1.8 | 人体躯干高度带（米），滤地面与高处噪声 |
| `--range-max` | 12.0 | 仅处理此半径内的点 |
| `--cell` | 0.15 | 聚类栅格边长（≈ DBSCAN eps） |
| `--min-pts` | 8 | 簇最少点数 |
| `--size-min/--size-max` | 0.3 / 1.0 | 簇最大外接边长范围（人体过滤） |
| `--min-hits` | 3 | 跟踪确认所需连续命中帧数（降误报） |
| `--gate-m` | 0.6 | 跨帧关联门限（米） |
| `--confidence` | 0.85 | detection 置信度（≥0.714 才 HIGH 自动告警） |

## 测试

```bash
PYTHONPATH=. python -m pytest tests/ -v     # 15 个用例，纯 numpy，无需 ROS2
```

覆盖：围栏几何（凸/凹/边界）、跟踪确认/丢失、检测（区内 N 帧触发 / 区外 / 太小 / 短暂 / restricted / 离开放行）。

## 已知限制 / 后续（阶段 3）

- **静止入侵者**：当前靠"持续 N 帧 + 人体尺寸"，能抓慢走/站立者；完全静止且从未动过的目标需加"空防区静态基线相减"才能补。
- **误报**：odom 帧 + 尺寸过滤 + min_hits 已滤掉大部分；残余按现场调 `min-hits`/`size-*`/`--cell`。
- **节点异常退出**：入侵标记可能残留前端；可加前端按 timestamp 过期（当前未做）。
- 不重构 dds_web_bridge、不改后端三服务、不并入身份融合分。
