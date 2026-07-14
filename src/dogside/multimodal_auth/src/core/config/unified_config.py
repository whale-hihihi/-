"""统一配置管理器（任务3.1）。

把分散在 config/default.yaml + config.yaml + 环境变量 + 代码常量中的配置
统一到一个加载入口，支持环境隔离、运行时更新、订阅通知。

加载优先级（高者覆盖低者）：
    1. set(key, value) 运行时覆盖
    2. SYSTEM_CONFIG__SECTION__KEY 形式的环境变量
    3. config/<env>.yaml 环境覆盖（dev / test / prod）
    4. config/default.yaml + 根目录 config.yaml 基础
    5. 内置默认值（DEFAULT_CONFIG）

线程安全：所有读写都通过 _lock 保护。
向后兼容：旧的 src/core/config/config_loader.py 保留不动；新代码推荐用 UnifiedConfig。
"""
from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

# ───────── 默认配置（最终回退值）─────────
DEFAULT_CONFIG: dict[str, Any] = {
    "system": {
        "name": "多模态身份验证系统",
        "version": "1.0.0",
        "debug": False,
    },
    "environment": "dev",
    "camera": {
        "rgb_source": 0,
        "thermal_source": 1,
        "width": 1280,
        "height": 720,
        "fps": 30,
    },
    "rgb_pipeline": {
        "yolo_model_path": "data/models/yolov8n.pt",
        "conf_threshold": 0.5,
        "nms_threshold": 0.7,
        "input_size": [640, 640],
        "high_score_threshold": 0.5,
        "low_score_threshold": 0.1,
        "match_threshold": 0.7,
        "max_age": 30,
        "min_hits": 3,
        "min_track_frames": 5,
        "min_displacement": 15.0,
        "max_velocity_variance": 30.0,
        "max_bbox_area_ratio": 0.8,
    },
    "blackboard": {
        "expiry_sec": 30.0,
    },
    "decision": {
        "theta_pass": 0.75,
        "theta_alarm": 0.35,
        "smooth_frames": 30,
    },
    "face": {
        "quality_threshold": 0.4,
    },
    "gait": {
        "seq_length": 30,
        "min_consensus": 0.7,
        "silhouette": {
            "method": "otsu",           # "otsu" | "yolo_seg"
            "model_path": "models/yolov8n-seg.pt",
            "conf_threshold": 0.5,
            "target_size": [64, 44],
            "use_tensorrt": False,
        },
    },
    "thermal": {
        "lambda_sens": 0.5,
        "metric": "chi2",               # "chi2" | "cosine"
    },
    "fusion": {
        "distance": {
            "near_max": 5.0,
            "mid_max": 15.0,
        },
        "reflow": {
            "gait": 0.50,
            "thermal": 0.35,
            "body": 0.15,
        },
        "weights": {
            "far":   {"gait": 0.40, "thermal": 0.30, "body": 0.20, "face": 0.10},
            "mid":   {"gait": 0.25, "thermal": 0.25, "body": 0.15, "face": 0.35},
            "near":  {"gait": 0.10, "thermal": 0.10, "body": 0.10, "face": 0.70},
        },
        "continuous_gating": False,
        "sigmoid": {
            "T_mid": 2.0,
            "T_far": 2.0,
        },
    },
    "whitelist": {
        "n_prototypes": 3,
        "hnsw": {
            "M": 16,
            "ef_construction": 200,
            "ef_search": 50,
            "top_k": 20,
        },
        "shortlist_max": 20,
        "consensus": {
            "threshold": 0.90,
            "k": 5,
            "min_consensus": 0.70,
        },
        "data_dir": "data/whitelist/hnsw",
    },
    "occlusion": {
        "mask_gradient_threshold": 50.0,
        "cover_gradient_threshold": 40.0,
        "mask_confidence_threshold": 0.6,
        "face_weight_adjustment": 0.3,
    },
    "logging": {
        "level": "INFO",
        "file": "logs/system.log",
    },
    # ── Phase 3: ESKF 多源时空融合 ──
    "eskf": {
        "update_rate_hz": 30,
        "process_noise": {
            "position": 0.01,
            "velocity": 0.1,
            "orientation": 0.001,
        },
        "observation_noise": {
            "lidar_position": 0.05,
            "vision_pixel": 10.0,
            "depth_meters": 0.1,
        },
        "covariance_intersection": {
            "use_ci": True,
        },
        "alignment_buffer_size": 200,
        "max_consecutive_misses": 5,
        "min_updates_for_tracking": 3,
    },
    # ── Phase 3: Depth Anything V2 单目深度估计 ──
    "depth": {
        "model_path": "models/depth_anything_v2_vits.onnx",
        "engine_path": "models/depth_anything_v2_vits.trt",
        "backend": "onnx",
        "input_size": [518, 518],
        "calibration": {
            "buffer_size": 100,
            "forgetting_factor": 0.99,
            "min_correspondences": 10,
            "scale_init": 10.0,
            "shift_init": 0.0,
        },
    },
    # ── Phase 3: MPC 模型预测控制 ──
    "mpc": {
        "horizon": 10,
        "dt": 0.1,
        "q_pos": [1.0, 1.0],
        "q_theta": 0.5,
        "r_accel": [0.1, 0.05],
        "constraints": {
            "v_max": 1.5,
            "omega_max": 1.0,
            "a_max": 8.0,
            "alpha_max": 4.0,
            "safe_distance_min": 2.0,
            "safe_distance_max": 5.0,
        },
        "solver": "osqp",
        "solver_warm_start": True,
        "solver_max_iter": 200,
    },
    # ── Phase 3: 主动跟随 FSM ──
    "follow": {
        "fov_half_angle_deg": 60.0,
        "detect_timeout_s": 10.0,
        "verify_timeout_s": 30.0,
        "target_lost_timeout_s": 3.0,
        "alarm_duration_s": 15.0,
        "safe_distance_min": 2.0,
        "safe_distance_max": 5.0,
        "snapshot_frames_required": 30,
        "led_brightness": 0.8,
        "auto_return_enabled": True,
    },
    # ── Phase 3: TEB 局部规划 (P2) ──
    "teb": {
        "enabled": False,
        "config_file": "config/teb_follow_params.yaml",
        "replan_interval_s": 0.1,
    },
}


def _deep_merge(base: dict, overlay: dict) -> dict:
    """递归合并 overlay 到 base，overlay 优先。返回新 dict。"""
    if not isinstance(base, dict) or not isinstance(overlay, dict):
        return copy.deepcopy(overlay)
    result = copy.deepcopy(base)
    for k, v in overlay.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def _dotted_get(data: dict, dotted_key: str, default: Any = None) -> Any:
    cur: Any = data
    for part in dotted_key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def _dotted_set(data: dict, dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur = data
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


class UnifiedConfig:
    """统一配置管理器，线程安全。

    使用方式：
        cfg = UnifiedConfig()                  # 默认环境 dev
        cfg = UnifiedConfig(env="prod")        # 显式指定
        cfg = UnifiedConfig.from_env()         # 全局单例

        theta_pass = cfg.get("decision.theta_pass", 0.75)
        cfg.set("decision.theta_pass", 0.70)
        cfg.subscribe("decision.theta_pass", my_callback)
    """

    _singleton: "UnifiedConfig | None" = None
    _singleton_lock = threading.Lock()

    ENV_VAR_PREFIX = "SYSTEM_CONFIG__"

    def __init__(
        self,
        env: str | None = None,
        base_dir: str | Path | None = None,
        extra_yaml_files: list[str | Path] | None = None,
    ):
        self.env: str = env or os.environ.get("APP_ENV", "dev")
        self.base_dir: Path = Path(base_dir) if base_dir else Path("config")
        self.extra_yaml_files: list[Path] = [Path(p) for p in (extra_yaml_files or [])]

        self._lock = threading.RLock()
        self._values: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        # _runtime_overrides：运行时 set() 写入的覆盖，priority 最高，reload 后保留
        self._runtime_overrides: dict[str, Any] = {}
        # _listeners：{dotted_key: [callback, ...]}；callback 接收 (key, old, new)
        self._listeners: dict[str, list[Callable[[str, Any, Any], None]]] = {}

        self.reload()

    # ───────── 加载 ─────────
    def reload(self) -> None:
        """重新加载所有 YAML + 环境变量，保留运行时覆盖。"""
        merged: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        merged["environment"] = self.env

        # 1) 基础配置文件（按优先级低到高）
        for path in self._candidate_yaml_paths():
            data = self._load_yaml(path)
            if data:
                merged = _deep_merge(merged, data)

        # 2) 环境变量覆盖（优先级仅次于运行时 set）
        merged = self._apply_env_vars(merged)

        # 3) 运行时覆盖（reload 后仍生效）
        if self._runtime_overrides:
            merged = _deep_merge(merged, self._runtime_overrides)
            merged["environment"] = self.env  # 保护 env 字段

        with self._lock:
            old = self._values
            self._values = merged

        # 4) 对外通知（仅对监听了的 key）
        self._notify_diff(old, merged)

    def _candidate_yaml_paths(self) -> list[Path]:
        """候选 YAML 路径，按优先级从低到高排列。"""
        paths: list[Path] = [
            self.base_dir / "default.yaml",
            Path("config.yaml"),  # 兼容老的根目录系统配置
        ]
        # 环境覆盖
        if self.env:
            paths.append(self.base_dir / f"{self.env}.yaml")
        # 用户额外的覆盖文件
        paths.extend(self.extra_yaml_files)
        return paths

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any] | None:
        if not path.exists() or not path.is_file():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, yaml.YAMLError):
            return None

    def _apply_env_vars(self, data: dict[str, Any]) -> dict[str, Any]:
        """把 SYSTEM_CONFIG__SECTION__KEY 形式的环境变量写入配置。"""
        result = copy.deepcopy(data)
        for env_name, env_val in os.environ.items():
            if not env_name.startswith(self.ENV_VAR_PREFIX):
                continue
            key_chain = env_name[len(self.ENV_VAR_PREFIX):].lower().split("__")
            parsed_val = self._parse_env_value(env_val)
            _dotted_set(result, ".".join(key_chain), parsed_val)
        return result

    @staticmethod
    def _parse_env_value(raw: str) -> Any:
        """尝试把环境变量字符串解析为 int/float/bool/None，否则保留字符串。"""
        s = raw.strip()
        if s.lower() in ("true", "yes", "on"):
            return True
        if s.lower() in ("false", "no", "off"):
            return False
        if s.lower() in ("none", "null", "~"):
            return None
        try:
            return int(s)
        except ValueError:
            pass
        try:
            return float(s)
        except ValueError:
            pass
        return s

    # ───────── 访问 ─────────
    def get(self, dotted_key: str, default: Any = None) -> Any:
        with self._lock:
            return _dotted_get(self._values, dotted_key, default)

    def get_int(self, key: str, default: int = 0) -> int:
        v = self.get(key, default)
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        v = self.get(key, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        v = self.get(key, default)
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() in ("1", "true", "yes", "on")
        if isinstance(v, (int, float)):
            return bool(v)
        return default

    def get_list(self, key: str, default: list | None = None) -> list:
        v = self.get(key, default if default is not None else [])
        return list(v) if isinstance(v, (list, tuple)) else (default or [])

    def all(self) -> dict[str, Any]:
        """返回配置快照（深拷贝，调用方可自由修改）。"""
        with self._lock:
            return copy.deepcopy(self._values)

    def keys(self) -> Iterator[str]:
        with self._lock:
            return iter(list(self._values.keys()))

    # ───────── 运行时修改 ─────────
    def set(self, dotted_key: str, value: Any, *, persist_to_disk: bool = False) -> None:
        """运行时设置某项配置。默认不写盘。

        Args:
            dotted_key: 点号分隔键，如 "decision.theta_pass"。
            value: 新值。
            persist_to_disk: True 时把当前配置快照写到 base_dir/<env>.yaml。
        """
        old_value = self.get(dotted_key)
        with self._lock:
            _dotted_set(self._values, dotted_key, copy.deepcopy(value))
            _dotted_set(self._runtime_overrides, dotted_key, copy.deepcopy(value))
        self._dispatch(dotted_key, old_value, value)

        if persist_to_disk:
            self._persist_runtime_overrides()

    def _persist_runtime_overrides(self) -> None:
        target = self.base_dir / f"{self.env}.yaml"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            snapshot = copy.deepcopy(self._values)
        with open(target, "w", encoding="utf-8") as f:
            yaml.safe_dump(snapshot, f, allow_unicode=True, sort_keys=False)

    # ───────── 订阅 ─────────
    def subscribe(
        self,
        dotted_key: str,
        callback: Callable[[str, Any, Any], None],
    ) -> Callable[[], None]:
        """订阅某 key 的变化。返回取消订阅的函数。

        Callback 签名：callback(dotted_key, old_value, new_value)
        """
        with self._lock:
            self._listeners.setdefault(dotted_key, []).append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                lst = self._listeners.get(dotted_key, [])
                if callback in lst:
                    lst.remove(callback)

        return _unsubscribe

    def _dispatch(self, dotted_key: str, old_value: Any, new_value: Any) -> None:
        """触发 key 的所有订阅者（在锁外执行 callback）。"""
        with self._lock:
            listeners = list(self._listeners.get(dotted_key, []))
        for cb in listeners:
            try:
                cb(dotted_key, old_value, new_value)
            except Exception:  # noqa: BLE001
                # 订阅者失败不应影响配置写入
                pass

    def _notify_diff(self, old: dict, new: dict) -> None:
        """reload 后对比新旧值，对监听的 key 触发回调。"""
        with self._lock:
            watched_keys = list(self._listeners.keys())
        for key in watched_keys:
            old_v = _dotted_get(old, key)
            new_v = _dotted_get(new, key)
            if old_v != new_v:
                self._dispatch(key, old_v, new_v)

    # ───────── 环境切换 ─────────
    def switch_env(self, env: str) -> None:
        """切换到新环境并 reload。"""
        with self._lock:
            self.env = env
        self.reload()

    def list_available_envs(self) -> list[str]:
        """扫描 base_dir 下所有 <name>.yaml 文件，返回环境名列表。"""
        if not self.base_dir.is_dir():
            return ["dev"]  # DEFAULT_CONFIG 中的默认环境
        return sorted(
            p.stem for p in self.base_dir.glob("*.yaml")
            if p.stem not in ("default",)
        )

    # ───────── 单例 ─────────
    @classmethod
    def from_env(cls, **kwargs) -> "UnifiedConfig":
        """获取/创建全局单例。首次调用时初始化，后续调用复用。"""
        with cls._singleton_lock:
            if cls._singleton is None:
                cls._singleton = cls(**kwargs)
        return cls._singleton

    @classmethod
    def reset_singleton(cls) -> None:
        """销毁全局单例（主要供测试使用）。"""
        with cls._singleton_lock:
            cls._singleton = None

    # ───────── 模块常量同步（任务3.1 遗留 TD-3 修复）─────────
    # YAML 配置 key → src/data/interfaces/config.py 模块属性的映射表。
    # 业务模块（fusion_scorer / traffic_light / frame_orchestrator 等）在
    # import 时把 config.py 的常量绑定为本地名字（如 `from .config import THETA_PASS`），
    # 因此运行时改 YAML 不会自动反映到这些已导入的本地名字。
    # bootstrap_module_constants() 显式回写 config.py 的模块属性，保证
    # 通过 config.X 访问的代码能看到 YAML 值。
    #
    # 已通过 `from .config import X` 直接绑定的本地名仍指向旧值，需要业务
    # 模块改为 `import src.data.interfaces.config as cfg; cfg.THETA_PASS` 才能受益。
    # 这是阶段A 已知的妥协；阶段B 重构 fusion_scorer 时可统一改写。
    _CONFIG_MODULE_MAP: dict[str, str] = {
        "blackboard.expiry_sec": "BLACKBOARD_EXPIRY_SEC",
        "decision.theta_pass": "THETA_PASS",
        "decision.theta_alarm": "THETA_ALARM",
        "decision.smooth_frames": "DECISION_SMOOTH_FRAMES",
        "face.quality_threshold": "FACE_QUALITY_THRESHOLD",
        "gait.seq_length": "GAIT_SEQ_LENGTH",
        "gait.min_consensus": "GAIT_MIN_CONSENSUS",
        "fusion.distance.near_max": "DISTANCE_NEAR_MAX",
        "fusion.distance.mid_max": "DISTANCE_MID_MAX",
        "thermal.lambda_sens": "THERMAL_LAMBDA_SENS",
        "thermal.metric": "THERMAL_METRIC",
        "whitelist.n_prototypes": "WHITELIST_N_PROTOTYPES",
        "whitelist.hnsw.M": "HNSW_M",
        "whitelist.hnsw.ef_construction": "HNSW_EF_CONSTRUCTION",
        "whitelist.hnsw.ef_search": "HNSW_EF_SEARCH",
        "whitelist.hnsw.top_k": "HNSW_TOP_K",
        "whitelist.shortlist_max": "WHITELIST_SHORTLIST_MAX",
        "whitelist.consensus.threshold": "WHITELIST_CONSENSUS_THRESHOLD",
        "whitelist.consensus.k": "WHITELIST_CONSENSUS_K",
        "whitelist.consensus.min_consensus": "WHITELIST_MIN_CONSENSUS",
        "whitelist.data_dir": "WHITELIST_DATA_DIR",
        "fusion.continuous_gating": "FUSION_CONTINUOUS_GATING",
        "fusion.sigmoid.T_mid": "SIGMOID_T_MID",
        "fusion.sigmoid.T_far": "SIGMOID_T_FAR",
        "gait.silhouette.method": "SILHOUETTE_METHOD",
        "gait.silhouette.model_path": "YOLO_SEG_MODEL_PATH",
        "gait.silhouette.conf_threshold": "YOLO_SEG_CONF_THRESHOLD",
        "occlusion.mask_gradient_threshold": "OCCLUSION_MASK_GRADIENT_THRESHOLD",
        "occlusion.cover_gradient_threshold": "OCCLUSION_COVER_GRADIENT_THRESHOLD",
        "occlusion.mask_confidence_threshold": "OCCLUSION_MASK_CONFIDENCE_THRESHOLD",
        "occlusion.face_weight_adjustment": "OCCLUSION_FACE_WEIGHT_ADJUSTMENT",
        # Phase 3: ESKF
        "eskf.update_rate_hz": "ESKF_UPDATE_RATE_HZ",
        "eskf.observation_noise.lidar_position": "ESKF_OBS_NOISE_LIDAR_POS",
        "eskf.observation_noise.vision_pixel": "ESKF_OBS_NOISE_VISION_PX",
        "eskf.observation_noise.depth_meters": "ESKF_OBS_NOISE_DEPTH_M",
        "eskf.covariance_intersection.use_ci": "ESKF_USE_CI",
        # Phase 3: Depth
        "depth.model_path": "DEPTH_MODEL_PATH",
        "depth.engine_path": "DEPTH_ENGINE_PATH",
        # Phase 3: MPC
        "mpc.horizon": "MPC_HORIZON",
        "mpc.dt": "MPC_DT",
        "mpc.constraints.v_max": "MPC_V_MAX",
        "mpc.constraints.omega_max": "MPC_OMEGA_MAX",
        "mpc.constraints.safe_distance_min": "MPC_SAFE_DIST_MIN",
        "mpc.constraints.safe_distance_max": "MPC_SAFE_DIST_MAX",
        "mpc.solver": "MPC_SOLVER",
        # Phase 3: Follow FSM
        "follow.detect_timeout_s": "FOLLOW_DETECT_TIMEOUT_S",
        "follow.verify_timeout_s": "FOLLOW_VERIFY_TIMEOUT_S",
        "follow.target_lost_timeout_s": "FOLLOW_TARGET_LOST_TIMEOUT_S",
        "follow.alarm_duration_s": "FOLLOW_ALARM_DURATION_S",
        "follow.auto_return_enabled": "FOLLOW_AUTO_RETURN_ENABLED",
    }

    @classmethod
    def bootstrap_module_constants(cls, *, strict: bool = False) -> dict[str, tuple[Any, Any]]:
        """把当前 YAML 配置同步到 src.data.interfaces.config 的模块属性。

        应在 main.py / 测试 setUp 早期调用一次，确保业务模块通过
        `import src.data.interfaces.config as cfg; cfg.THETA_PASS` 读到的
        是 YAML 配置的值，而非源代码字面量。

        Args:
            strict: True 时若 YAML 缺失某个 key 抛 KeyError；False 时跳过。

        Returns:
            {module_attr_name: (old_value, new_value)}，便于审计/日志。
        """
        import src.data.interfaces.config as cfg

        instance = cls.from_env()
        changes: dict[str, tuple[Any, Any]] = {}
        for yaml_key, attr_name in cls._CONFIG_MODULE_MAP.items():
            old = getattr(cfg, attr_name, None)
            new = instance.get(yaml_key, old)
            if new is None:
                if strict:
                    raise KeyError(f"YAML 缺失配置 key: {yaml_key}")
                continue
            setattr(cfg, attr_name, new)
            changes[attr_name] = (old, new)
        return changes

    # ───────── 兼容旧接口 ─────────
    def to_dict(self) -> dict[str, Any]:
        """兼容 src/core/config/config_loader.py 的 ConfigLoader.config 属性。"""
        return self.all()


def get_unified_config() -> UnifiedConfig:
    """便捷函数：获取全局 UnifiedConfig 单例。"""
    return UnifiedConfig.from_env()


__all__ = [
    "UnifiedConfig",
    "DEFAULT_CONFIG",
    "get_unified_config",
]
