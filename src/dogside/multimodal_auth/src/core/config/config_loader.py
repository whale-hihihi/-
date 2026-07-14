"""
配置加载器模块
负责加载和管理系统配置
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional


class ConfigLoader:
    """配置加载器"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置加载器

        Args:
            config_path: 配置文件路径，默认为config.yaml
        """
        self.config_path = config_path or "config.yaml"
        self.config = {}
        self.load_config()

    def load_config(self) -> Dict[str, Any]:
        """
        加载配置文件

        Returns:
            配置字典
        """
        config_file = Path(self.config_path)

        if not config_file.exists():
            # 创建默认配置
            self.config = self.get_default_config()
            self.save_config()
            return self.config

        if config_file.suffix == '.json':
            with open(config_file, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        elif config_file.suffix in ['.yaml', '.yml']:
            with open(config_file, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_file.suffix}")

        return self.config

    def save_config(self):
        """保存配置到文件"""
        config_file = Path(self.config_path)

        if config_file.suffix == '.json':
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        elif config_file.suffix in ['.yaml', '.yml']:
            with open(config_file, 'w', encoding='utf-8') as f:
                yaml.dump(self.config, f, default_flow_style=False,
                          allow_unicode=True, sort_keys=False)

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置项

        Args:
            key: 配置键，支持点分隔的嵌套键
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any):
        """
        设置配置项

        Args:
            key: 配置键，支持点分隔的嵌套键
            value: 配置值
        """
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def get_default_config(self) -> Dict[str, Any]:
        """
        获取默认配置

        Returns:
            默认配置字典
        """
        return {
            "system": {
                "name": "多模态身份验证系统",
                "version": "1.0.0",
                "debug": False
            },
            "camera": {
                "rgb_source": 0,
                "thermal_source": 1,
                "width": 1280,
                "height": 720,
                "fps": 30
            },
            "models": {
                "yolo": {
                    "model_path": "models/yolo/yolov8n.pt",
                    "confidence_threshold": 0.5,
                    "iou_threshold": 0.45
                },
                "gait": {
                    "model_path": "models/gait/OpenGait",
                    "embedding_dim": 256
                },
                "face": {
                    "model_path": "models/face/arcface",
                    "embedding_dim": 512
                },
                "thermal": {
                    "model_path": "models/thermal/lbp_hog",
                    "confidence_threshold": 0.6
                }
            },
            "fusion": {
                "weights": {
                    "gait": 0.4,
                    "face": 0.3,
                    "body": 0.2,
                    "thermal": 0.1
                },
                "decision_threshold": 0.7
            },
            "logging": {
                "level": "INFO",
                "file": "logs/system.log",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            },
            "performance": {
                "enable_monitoring": True,
                "log_interval": 60,
                "alert_threshold": 30  # 帧处理时间超过30秒报警
            }
        }