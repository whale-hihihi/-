# 人脸 & 身体特征识别模块 — 交付说明

> 模块路径: `face_body_features/`
> 用途: Go2 巡逻系统 — 人脸嵌入提取 + 身体宽高比分析，输出 `S_face` / `S_body` 分数供多模态融合层使用。

---

## 1. 目录结构

```
face_body_features/
├── face_embedding.py      # 核心模块：人脸检测(SCRFD) + 质量评估 + ArcFace嵌入 + 余弦相似度 → S_face
├── body_ratio.py          # 身体宽高比：bbox → ratio → EMA平滑 → 白名单比对 → S_body
├── whitelist_db.py        # 白名单管理：人脸嵌入库 + 身体比例库 (JSON持久化)
├── feature_writer.py      # 黑板写入接口：线程安全的内存字典，供多模态融合层读取
├── register_tool.py       # CLI注册工具：从照片/视频注册人员到白名单
├── quick_test.py          # 一键测试工具：采集→注册→实时识别
├── standalone_test.py     # 独立自测脚本：照片测试/摄像头测试/相似度矩阵
├── visual_test.py         # 可视化测试：标注人脸框+生成HTML报告
├── download_test_data.py  # 测试数据下载器：AT&T / LFW数据集
├── requirements.txt       # Python依赖
├── __init__.py
├── models/                # ONNX模型文件
│   ├── det_10g.onnx       # SCRFD人脸检测器 (~17MB)
│   ├── w600k_r50.onnx     # ArcFace人脸嵌入模型 (~167MB)
│   ├── 2d106det.onnx      # 106点关键点检测 (~4.8MB)
│   ├── 1k3d68.onnx        # 3D关键点 (~137MB)
│   └── genderage.onnx     # 性别年龄估计 (~1.3MB)
└── data/
    ├── face_whitelist.json # 人脸白名单 {姓名: [嵌入向量, ...]}
    └── body_whitelist.json # 身体白名单 {姓名: ratio均值}
```

---

## 2. 核心接口说明

### 2.1 FaceEmbeddingExtractor (`face_embedding.py`)

**人脸识别主流程**: 图像 → SCRFD检测 → 质量评估(Q_face) → ArcFace嵌入 → 余弦比对白名单 → S_face

```python
from face_embedding import FaceEmbeddingExtractor

extractor = FaceEmbeddingExtractor(
    model_path="models/w600k_r50.onnx",       # ArcFace模型
    whitelist_path="data/face_whitelist.json",  # 人脸白名单
    det_model_path="models/det_10g.onnx",       # SCRFD检测器(可选, 默认同目录)
    use_gpu=True,                               # 是否使用CUDA
)

# 完整流程：face_crop → (S_face, Q_face)
s_face, q_face = extractor.process(track_id, face_crop)

# 也可传入上游预检测的关键点，避免重复检测
s_face, q_face = extractor.process(track_id, face_crop, pre_detected_kps=kps_5x2)

# 单独使用各环节
q_face, landmarks = extractor.assess_quality(face_crop)      # 质量评估 + 5点关键点
aligned = extractor.align_face(face_crop, landmarks)          # 人脸对齐
embedding = extractor.get_embedding(aligned)                   # 提取512维嵌入
s_face, best_name = extractor.compute_similarity(embedding)   # 白名单比对
```

**输出说明**:
| 输出 | 范围 | 含义 |
|------|------|------|
| `S_face` | [0, 1] | 人脸匹配得分，越接近1越可能是白名单人员 |
| `Q_face` | [0, 1] | 人脸质量分数，< 0.4 建议跳过 ArcFace 推理 |
| `best_name` | str | 最佳匹配人员姓名，无匹配时为 "UNKNOWN" |

**质量评估组成**: Q_face = 0.3 × 模糊度 + 0.5 × 姿态分 + 0.2 × 检测置信度

### 2.2 BodyRatioExtractor (`body_ratio.py`)

**身体比例流程**: bbox → height/width → EMA平滑 → 白名单比对 → S_body

```python
from body_ratio import BodyRatioExtractor

body = BodyRatioExtractor(
    whitelist_path="data/body_whitelist.json",
    ema_alpha=0.1,  # EMA平滑系数
)

# 完整流程：bbox → S_body
s_body = body.process(track_id, bbox_xyxy)

# 也可单独调用
ratio = body.compute_ratio((x1, y1, x2, y2))  # 计算 height/width
ema_ratio = body.update_ema(track_id, ratio)    # EMA平滑
s_body, name = body.compute_score(ema_ratio)    # 白名单比对

# 追踪目标消失时清除状态
body.reset_track(track_id)
```

### 2.3 FeatureWriter (`feature_writer.py`)

**黑板写入接口**: 线程安全的内存字典，供多模态融合层读取所有模态特征。

```python
from feature_writer import FeatureWriter

writer = FeatureWriter()

# 写入特征
writer.write_feature(track_id, "face", s_face, {"Q_face": q_face})
writer.write_feature(track_id, "body", s_body)

# 读取
data = writer.read(track_id)      # 某个track的全部数据
all_data = writer.read_all()      # 全部黑板数据

# 清理
writer.remove_track(track_id)
writer.cleanup_older_than(max_age_seconds=30.0)
```

**黑板数据格式示例**:
```json
{
  "T-001": {
    "created_at": 1716300000.0,
    "face": 0.85,
    "face_ts": 1716300001.0,
    "face_Q_face": 0.72,
    "body": 0.6,
    "body_ts": 1716300001.1
  }
}
```

### 2.4 WhitelistDB (`whitelist_db.py`)

**白名单持久化管理**:

```python
from whitelist_db import WhitelistDB

db = WhitelistDB("data/face_whitelist.json", "data/body_whitelist.json")
db.load()

# 注册
db.register_face("张三", [embedding1, embedding2])  # 多张人脸嵌入
db.register_body("张三", [2.3, 2.4, 2.35])          # 多帧身体比例(自动取均值)
db.save()

# 查询
names = db.list_names()                     # 所有已注册人员
gallery = db.get_face_gallery()             # [(name, mean_embedding), ...]
body_gallery = db.get_body_gallery()        # [(name, ratio), ...]
```

---

## 3. 白名单数据格式

### face_whitelist.json
```json
{
  "张三": [
    [0.012, -0.034, 0.056, ...],  // 512维嵌入向量 (第1张)
    [0.015, -0.031, 0.052, ...],  // 512维嵌入向量 (第2张)
  ],
  "李四": [
    [0.008, -0.028, 0.061, ...],
  ]
}
```

### body_whitelist.json
```json
{
  "张三": 2.35,
  "李四": 1.82
}
```

---

## 4. 多模态融合集成指南

### 4.1 作为子模块集成

```python
import sys
sys.path.insert(0, "face_body_features")

from face_embedding import FaceEmbeddingExtractor
from body_ratio import BodyRatioExtractor
from feature_writer import FeatureWriter
from whitelist_db import WhitelistDB
```

### 4.2 典型调用流程

```python
# 1. 初始化（程序启动时）
face_ext = FaceEmbeddingExtractor(
    model_path="models/w600k_r50.onnx",
    whitelist_path="data/face_whitelist.json",
    use_gpu=True,
)
body_ext = BodyRatioExtractor("data/body_whitelist.json")
writer = FeatureWriter()

# 2. 每帧处理（上游提供 face_crop, bbox, track_id）
# face_crop: 人脸裁剪区域 (numpy BGR)
# bbox: (x1, y1, x2, y2) 人体检测框
# track_id: 追踪ID

s_face, q_face = face_ext.process(track_id, face_crop)
s_body = body_ext.process(track_id, bbox)

# 3. 写入黑板
writer.write_feature(track_id, "face", s_face, {"Q_face": q_face})
writer.write_feature(track_id, "body", s_body)

# 4. 融合层读取所有模态数据
all_features = writer.read(track_id)
# all_features = {"face": 0.85, "face_Q_face": 0.72, "body": 0.6, ...}

# 5. 目标消失时清理
body_ext.reset_track(track_id)
writer.remove_track(track_id)
```

### 4.3 FeatureWriter 黑板接口说明

`FeatureWriter` 是线程安全的内存字典，设计用于多模态融合场景：
- 每个模态独立写入自己的分数和元数据
- 融合层通过 `read(track_id)` 一次性读取所有模态数据
- 支持 `cleanup_older_than()` 过期清理

**替换建议**: 如果多模态融合使用 ROS/共享内存等其他黑板机制，可将 `FeatureWriter` 替换为对应的写入接口，只需保证调用签名一致即可。

---

## 5. 注册新人员

### 方式一：CLI工具
```bash
# 从照片目录注册（每张照片包含一张人脸）
python register_tool.py --name 张三 --photos-dir ./photos/张三/

# 从视频注册（自动抽帧）
python register_tool.py --name 张三 --video ./videos/张三.mp4 --frames 30

# 查看已注册人员
python register_tool.py --list
```

### 方式二：一键工具
```bash
# 1. 采集照片（打开摄像头，空格拍照，q退出）
python quick_test.py --capture --name 张三

# 2. 注册到白名单
python quick_test.py --register --name 张三

# 3. 实时识别测试
python quick_test.py --live
```

---

## 6. 测试验证

```bash
# 安装依赖
pip install -r requirements.txt

# 独立自测 — 用照片目录验证
python standalone_test.py --test-dir data/test_faces/ --matrix

# 可视化测试 — 生成HTML报告
python visual_test.py --test-dir data/test_faces/

# 摄像头实时测试
python visual_test.py --camera

# 身体比例模拟测试（无需模型）
python standalone_test.py --mock-body
```

---

## 7. 依赖说明

| 依赖 | 版本要求 | 用途 |
|------|---------|------|
| numpy | >= 1.21 | 数值计算 |
| opencv-python | >= 4.5 | 图像处理、人脸对齐 |
| onnxruntime | >= 1.16 | ArcFace ONNX 推理 |
| insightface | (可选) | SCRFD 人脸检测器 |
| mediapipe | >= 0.10 | standalone_test 摄像头测试用 |
| Pillow | >= 9.0 | 图像处理辅助 |

**注意**: `insightface` 是 SCRFD 人脸检测器的依赖。如果环境中未安装 insightface，`SCRFDDetector` 会抛出 ImportError。生产环境建议直接安装 insightface。

**GPU加速**: 安装 `onnxruntime-gpu` 替代 `onnxruntime` 可启用 CUDA 推理加速。

---

## 8. ONNX 模型说明（⚠️ 第三方预训练权重，非本项目训练）

> **学术诚信声明**：本目录下的 `.onnx` 模型权重**全部来自开源项目 InsightFace（DeepInsight/腾讯）发布的预训练模型**，**由 InsightFace 团队使用公开人脸数据集（WebFace600K 等）训练**，本项目**仅下载用于推理，未对其进行任何训练或微调，未修改任何权重参数**。原始训练数据（人脸图片）**不在本项目中**，本项目亦从未使用。
>
> 本项目原创的仅是：调用这些预训练模型的应用代码（`face_embedding.py`/`body_ratio.py` 等）与白名单注册流程（`register_tool.py`，将人员照片经模型提取为嵌入向量存入 `*_whitelist.json`，这是"注册/录入"而非"训练"）。

| 模型文件 | 大小 | 用途 | 是否本项目训练 |
|---------|------|------|:---:|
| det_10g.onnx | 17MB | SCRFD 人脸检测器（核心） | ✗ 第三方预训练 |
| w600k_r50.onnx | 167MB | ArcFace 人脸嵌入 512 维（核心，训练于 WebFace600K） | ✗ 第三方预训练 |
| 2d106det.onnx | 4.8MB | 106 点人脸关键点 | ✗ 第三方预训练 |
| 1k3d68.onnx | 137MB | 3D 68 点关键点 | ✗ 第三方预训练 |
| genderage.onnx | 1.3MB | 性别年龄估计 | ✗ 第三方预训练 |

**核心模型**（必须）: `det_10g.onnx` + `w600k_r50.onnx`
**辅助模型**（可选）: 其余三个模型当前代码未直接使用，保留备用。

**模型来源（官方下载）**: [InsightFace releases](https://github.com/deepinsight/insightface/releases)（对应 `buffalo_l` 模型包）。

### 获取与放置（纯源码包不含权重，需自行下载）
提交的源码包**不包含**这些权重文件（体积大且为第三方产物）。运行前请按以下步骤获取：
1. 从 [InsightFace releases](https://github.com/deepinsight/insightface/releases) 下载 `buffalo_l.zip`（或单独下载上述 5 个 `.onnx`）。
2. 解压后把这 5 个 `.onnx` 放到：
   ```
   src/dogside/face_body_features/models/
   ├── det_10g.onnx
   ├── w600k_r50.onnx
   ├── 2d106det.onnx
   ├── 1k3d68.onnx
   └── genderage.onnx
   ```
3. 代码默认从 `models/` 同目录加载（见 `face_embedding.py` 的 `det_model_path` 默认值），放置正确即可直接运行。

> 另：`data/face_whitelist.json` 中的人员（George_W_Bush 等）为 `download_test_data.py` 下载的 **LFW 公开测试集**，仅用于功能验证，非真实白名单。真实使用请用 `register_tool.py` 录入实际人员。

---

## 9. 性能参考

- **人脸嵌入提取**: ~30-50ms/张 (CPU, ArcFace w600k_r50)
- **人脸检测**: ~15-25ms/帧 (CPU, SCRFD det_10g, 640x640)
- **身体比例计算**: <1ms
- **建议**: GPU环境下人脸嵌入可降至 ~5-10ms
