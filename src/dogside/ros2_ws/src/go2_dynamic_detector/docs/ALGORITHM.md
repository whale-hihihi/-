# 算法原理 —— go2_dynamic_detector

本文面向需要理解算法细节的读者（评委、答辩老师、后续维护者）。每一步都标注对应的源文件/类/函数，确保"原理 ↔ 代码"可追溯。公式用 `$...$`（行内）书写，可在 GitHub / VSCode 下正常渲染。

---

## 一、任务定义

设机器人连续观测的 LiDAR 点云帧序列为 $\{P_t\}$，$P_t \subset \mathbb{R}^3$，且均在同一世界坐标系（`odom`）下。我们的任务是：

- **逐帧输出动态点掩码** $M_t$：$|M_t| = |P_t|$，$M_t(i)=1$ 表示第 $i$ 个点是动态点；
- **输出动态目标实例集合** $\{I_k\}$：每个 $I_k$ 是 $P_t$ 中被聚类并过滤后保留的一个动态目标（人、移动物体等）。

核心判据用一句话概括：

> **动态目标 = 在静态世界中"不该出现 / 不该消失"的点。**

也就是说，凡是相对于稳定的环境结构（墙、地、家具）"新冒出来"或"被带走"的回波，都判定为动态。这与经典的"运动物体分割（Moving Object Segmentation, MOS）"问题一致。

---

## 二、系统位置（为什么不需要自运动补偿）

一个常被忽视但关键的工程事实：本节点**不需要**任何 TF 变换或里程计补偿。

原因在上下游契约：

- 上游是 `go2_ros2_sdk` 的 `go2_driver_node`。它通过 WebRTC 通路从 Go2 获取机载 LiDAR 的体素地图，**在 SDK 内部已融合机器人 odometry**，把点云转换到 `odom` 世界系后再发布到 `/point_cloud2`。
- 因此本节点订阅到的每一帧 $P_t$ 已经在世界坐标系下、帧与帧之间空间对齐。可以直接在该系上做"背景差分"，无需引入 `tf2` / `tf2_sensor_msgs` 做额外补偿。

> **答辩可这么说**：本算法建立在上游已提供"配准好的世界系点云"这一前提上；正因如此，节点内部没有 TF 依赖，也省去了 SLAM / scan-matching，降低了复杂度与失败模式。若把本包接到一个发"机体系点云"的上游，则必须自行先做自运动补偿——本包假设这一步已完成。

---

## 三、算法原理

整体管线：**体素占据 → 静态背景建模 → 预热 → 变化检测 → DBSCAN 聚类 → 几何过滤**。下面逐节展开，每节给出对应代码位置与一句"答辩可这么说"式的总结。

### 1. 体素占据表示

把连续空间离散化为边长 `voxel_size`（默认 `0.05 m`）的立方体素网格。一个点 $p \in \mathbb{R}^3$ 所属体素的整数键为：

$$
\text{key}(p) = \left( \lfloor p_x / v \rfloor,\ \lfloor p_y / v \rfloor,\ \lfloor p_z / v \rfloor \right)
$$

其中 $v$ 为 `voxel_size`。一帧 $P_t$ 的占据体素集记为 $O_t$。

**对应代码**：`occupancy_background.py` 中 `OccupancyBackground.update`：
```python
keys = np.floor(points_xyz / self.voxel_size).astype(np.int64)
unique_keys = np.unique(keys, axis=0)   # 本帧被占据的体素集合 O_t
```

> **答辩可这么说**：这一步把"无限稠密的连续空间"压成"有限的整数键集合"，是后续所有统计的基础；同一个体素在一帧里被多个点击中，只计为一次占据。

### 2. 静态背景建模

为每个体素 $v$ 维护一个累计计数 $c(v)$：每当 $v$ 出现在某帧的 $O_t$ 中，$c(v) \mathrel{+}= 1$。判定准则：

$$
v \in \text{Background} \iff c(v) \ge \tau_{\text{static}}
$$

其中 $\tau_{\text{static}}$ 即参数 `static_threshold`（默认 `15`）。直观含义：

- 墙、地、家具 → 几乎每帧都被占据 → $c(v)$ 很大 → 判为静态背景；
- 行走的人、移动的物体 → 只在少数帧短暂出现 → $c(v)$ 很小 → 判为动态候选。

这一实现是"稀疏八叉树占据栅格（octree occupancy grid）"的轻量等价：用 Python `dict`（键为整数三元组、值为计数）取代带概率与光线投射的完整 OctoMap。

**对应代码**：`OccupancyBackground` 类成员 `self.counts: Dict[VoxelKey, int]`；`update` 内 `self.counts[key] = self.counts.get(key, 0) + 1`。

> **答辩可这么说**：我们没有用概率占据栅格，也没有做 free-space 的光线投射，只保留了"被占据次数"这一个统计量。这是有意的简化：室内结构稳定、点云已配准，简单计数足够区分永久结构与瞬态回波，且完全无外部依赖、可实时运行。

### 3. 预热

冷启动时 `self.counts` 为空，若立刻判动态，所有点都会因为 $c(v) < \tau_{\text{static}}$ 被误判为"动态"。为避免这种误报，设一个预热期 `warmup_frames`（默认 `30`，约 3 秒）：

$$
\text{if } t < t_{\text{warmup}} \Rightarrow M_t \equiv \mathbf{0}
$$

即预热期内只累积背景，全部点视为静态、不输出任何动态结果。

**对应代码**：`dynamic_point_mask` 开头：
```python
if self.frame_count < self.warmup_frames:
    return mask    # 全 False
```

> **答辩可这么说**：预热是经典的"先建模型、再用模型"思想，避免在背景还没收敛时产生大量假阳。

### 4. 变化检测（动态点）

预热结束后，对当前帧每个点查询其所在体素的计数：

$$
M_t(i) = 1 \iff c\bigl(\text{key}(p_i)\bigr) < \tau_{\text{static}}
$$

满足该条件的点构成动态候选集 $C_t = \{p_i \in P_t \mid M_t(i)=1\}$。

**对应代码**：`occupancy_background.py` 的 `dynamic_point_mask`，以及节点中的调用：
```python
self.bg.update(xyz)
mask = self.bg.dynamic_point_mask(xyz)
dyn = xyz[mask]   # C_t
```

> **答辩可这么说**：这就是"背景差分"——把当前观测与已建立的静态背景做对比，落进"低占据计数"体素的点就是"新出现的"回波，即动态点。

### 5. DBSCAN 聚类

$C_t$ 是一团散乱、未分组的点，需要聚成离散目标实例 $\{I_k\}$。选用 **DBSCAN**（基于密度的聚类），原因：

- 无需事先指定簇数（场景里可能 0 个、也可能多个目标）；
- 能自然地把孤立噪点标为 `label = -1` 丢弃。

DBSCAN 的两个参数：邻域半径 `cluster_eps`（默认 `0.15 m`）、核心点最小邻居数 `cluster_min_points`（默认 `8`）。

**对应代码**：`clustering.py` 的 `cluster_dynamic_points`，调用 Open3D 的实现：
```python
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
labels = pcd.cluster_dbscan(eps=eps, min_points=min_points)
```

> **答辩可这么说**：DBSCAN 是这一步的天然选择——室内目标数量未知、点云带噪，密度聚类既抗噪又不限定簇数。我们没有用 KMeans（需要先验簇数）或凝聚聚类（计算量大）。

### 6. 几何过滤

对每个 DBSCAN 簇计算轴对齐包围盒（AABB）与质心，按下述条件过滤：

- **高度区间**：簇的最高点 $z_{\max} \ge $ `min_height`，且最低点 $z_{\min} \le $ `max_height` —— 剔除地面溅点（太矮）与天花板/飞点（太高）；
- **包围盒对角线**：$\text{diag} \in [$ `min_size`, `max_size` $]$ —— 剔除过小碎片与过大区域（不太可能是一个目标）；
- **最少点数**：簇内点数 $\ge $ `min_cluster_points` —— 再滤一次稀疏噪点。

通过全部条件的簇成为最终实例 $I_k$，输出字典含 `centroid / min_corner / max_corner / size / n_points`，供节点构造 Marker。

**对应代码**：`clustering.py` 中段：
```python
if height_max < min_height:    continue
if height_min > max_height:    continue
if diag < min_size or diag > max_size:    continue
clusters.append({...})
```

> **答辩可这么说**：几何过滤是把领域知识塞进系统——室内动态目标的高度一定在 `[0.10, 2.00] m` 区间内、体积不会过大也不会是一两个散点。这一步显著提升精度，几乎零成本。

### 端到端数据流（对应 `dynamic_detector_node._on_cloud`）

1. 订阅 `/point_cloud2`（BEST_EFFORT，匹配上游发布策略），按 `process_every` 抽帧节流；
2. 取 `x/y/z`（skip NaN）→ `update(xyz)` 更新背景；
3. `dynamic_point_mask(xyz)` → 动态点 `dyn`；
4. `cluster_dynamic_points(dyn, ...)` → 实例列表 `clusters`；
5. 发布：`/dynamic_points`（红色 PointCloud2，BEST_EFFORT）+ `/dynamic_clusters`（CUBE + TEXT 标签，RELIABLE，避免 RViz 漏删/漏更新）。

---

## 四、相关工作与选型依据

为撑起学术厚度，下表列举 LiDAR 动态/运动目标分割方向的代表性工作，并给出在本项目（室内、稀疏体素点云、边缘算力、缺大规模室内标注）中的适用性判断。

| 方法 | 类别 | 特点 | 本项目适用性 |
|---|---|---|---|
| **ERASOR / ERASOR++**（ICRA'21 / IROS'24） | 几何、基于体素占据的"伪动态"剔除 | 针对车载建图，用多帧体素占据比率剔除动态点，纯几何、无需训练 | 思路与本包同源（占据统计），但面向户外大场景与高密度车载 LiDAR；本包是其更轻量的室内版本 |
| **Removert**（IROS'20） | 几何、基于 range image 的反复去除 | 把点云投影到 range image，按多帧一致性剔除动态像素 | 需要 range image 表示，对 Go2 的体素地图流不直接友好 |
| **4DMOS**（PRBonn, RAL'22） | 学习、稀疏 4D 卷积在线 MOS | 用稀疏 4D 卷积在时空体素上做在线运动物体分割，精度高 | 强力候选，但需训练数据与 GPU 推理；室内标注稀缺，域迁移代价高，边缘部署成本大 |
| **LiDAR-MOS / MotionSeg3D**（多种会议） | 学习、语义+运动联合分割 | 在大规模户外语义数据集上训练，区分静止/运动 | 同样受限于户外训练集与算力需求 |
| **Learning-free MOS**（IROS'25 类工作） | 几何、无学习在线 MOS | 用几何一致性/射线穿越判动态，无需训练 | 与本包理念最接近：无监督、可解释、可部署，但通常面向室外 |
| **本包（occupancy + DBSCAN）** | 几何、无学习 | 体素占据计数 + 密度聚类 + 几何过滤，纯 numpy/open3d | 适合室内稀疏体素点云、边缘算力、无标注；可解释、可实时 |

**选型理由**（综合约束）：

1. **室内 + 稀疏体素点云**：Go2 经 SDK 发布的不是密集旋转式 LiDAR 的环，而是体素地图，密度与车载场景差异大，学习类方法（4DMOS、MotionSeg3D）的预训练权重难以直接迁移；
2. **边缘算力**：Go2 机载或上位机算力有限，无法承担在线 4D 卷积推理；
3. **缺大规模室内标注**：监督方法在小数据室内场景下训练成本高、泛化差；
4. **可解释、可部署**：几何法每一步都可肉眼追踪（占据计数、阈值、聚类、包围盒），便于答辩与现场调参，出问题易定位。

> **答辩可这么说**：我们调研了 ERASOR、Removert、4DMOS 等代表性工作，它们或面向车载大场景、或依赖训练与 GPU。在"室内 + 稀疏体素点云 + 边缘算力 + 无标注"的综合约束下，一个轻量、可解释、可实时的几何方法是最务实的选择——这也是 ERASOR 系列"占据统计"思想在室内场景的精简实现。

---

## 五、局限与改进方向

诚实列出当前方法的边界，反而显得专业：

1. **长期静止会被吸收进背景**：一个动态目标如果完全静止停留时间足够长（占据计数累积到 `static_threshold`），会被当成静态结构吸收进背景，随后再移动时它的"原位置"会短暂被判为动态（出现"残影"），新位置也被判为动态。这是所有"基于多帧一致性"方法的共同特征。
2. **稀疏点云下小目标易漏检**：体素地图密度有限，远处或小尺寸目标（手部、小宠物）回波点数少，可能不满足 `cluster_min_points` / `min_size` 而被滤掉。
3. **无目标身份跟踪（tracking）**：当前只输出"本帧有哪些动态簇"，没有跨帧 ID 关联，无法给出"第 3 号人在持续移动"这样的轨迹。

**可改进方向**：

- 引入**遗忘因子**让背景缓慢衰减（指数滑动计数），缓解长期静止吸收问题；
- 接入 **4DMOS / 轻量在线 MOS** 模型作为更精准的前端，几何法作为兜底；
- 加上**多目标跟踪（如 SORT / 简单最近邻数据关联）**给簇分配稳定 ID；
- 用 **voxel-hash 向量化查询**替换 `dynamic_point_mask` 内的 Python 循环，进一步降 CPU。
