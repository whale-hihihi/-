"""
日志配置模块
提供统一的日志配置和管理

包含 SafeLogger 包装器：吞掉底层 logging 抛出的异常（如 OSError: 磁盘满），
防止 logger 故障传播到业务主流程（任务4.2 LR-005 发现的设计缺陷）。
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


class SafeLogger:
    """Logger 包装器：所有方法吞异常。

    用法：
        from src.core.logging.logging_config import get_safe_logger
        logger = get_safe_logger(__name__)
        logger.info("...")  # 即使磁盘满也不会抛 OSError

    业务层调用方应优先使用 get_safe_logger 而非 get_logger，
    避免日志写盘失败打断帧处理等关键路径。
    """

    __slots__ = ("_inner",)

    def __init__(self, logger: logging.Logger):
        self._inner = logger

    def __getattr__(self, name: str):
        """代理其他属性/方法（如 setLevel、handlers 等）到内部 logger。"""
        return getattr(self._inner, name)

    def _safe_call(self, level: str, msg, *args, **kwargs) -> None:
        try:
            getattr(self._inner, level)(msg, *args, **kwargs)
        except Exception:
            # logger 故障不应影响业务，静默吞掉
            pass

    def debug(self, msg, *args, **kwargs) -> None:
        self._safe_call("debug", msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs) -> None:
        self._safe_call("info", msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs) -> None:
        self._safe_call("warning", msg, *args, **kwargs)

    def warn(self, msg, *args, **kwargs) -> None:  # 兼容旧 API
        self._safe_call("warning", msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs) -> None:
        self._safe_call("error", msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs) -> None:
        self._safe_call("critical", msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs) -> None:
        self._safe_call("exception", msg, *args, **kwargs)

    def log(self, level, msg, *args, **kwargs) -> None:
        try:
            self._inner.log(level, msg, *args, **kwargs)
        except Exception:
            pass


class LoggingConfig:
    """日志配置管理器"""

    def __init__(self, log_level: str = "INFO", log_file: Optional[str] = None):
        """
        初始化日志配置

        Args:
            log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_file: 日志文件路径
        """
        self.log_level = getattr(logging, log_level.upper())
        self.log_file = log_file or "logs/system.log"
        self.loggers = {}

        # 确保日志目录存在
        log_path = Path(self.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def setup_logger(self, name: str) -> logging.Logger:
        """
        设置并返回日志记录器

        Args:
            name: 日志记录器名称

        Returns:
            配置好的日志记录器
        """
        if name in self.loggers:
            return self.loggers[name]

        logger = logging.getLogger(name)
        logger.setLevel(self.log_level)

        # 防止重复添加处理器
        if logger.handlers:
            return logger

        # 创建格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # 文件处理器
        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(self.log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        self.loggers[name] = logger
        return logger

    def get_logger(self, name: str) -> logging.Logger:
        """
        获取日志记录器

        Args:
            name: 日志记录器名称

        Returns:
            日志记录器
        """
        return self.setup_logger(name)


# 全局日志配置实例
_global_logging_config: Optional[LoggingConfig] = None


def get_logger(name: str, log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    获取全局日志记录器

    Args:
        name: 日志记录器名称
        log_level: 日志级别
        log_file: 日志文件路径

    Returns:
        日志记录器
    """
    global _global_logging_config

    if _global_logging_config is None:
        _global_logging_config = LoggingConfig(log_level, log_file)

    return _global_logging_config.get_logger(name)


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """
    设置全局日志配置

    Args:
        log_level: 日志级别
        log_file: 日志文件路径
    """
    global _global_logging_config
    _global_logging_config = LoggingConfig(log_level, log_file)


def get_safe_logger(name: str, log_level: str = "INFO", log_file: Optional[str] = None) -> SafeLogger:
    """获取 SafeLogger 包装的 logger，吞掉底层异常。

    业务层（FrameOrchestrator / SystemManager 等）应优先使用此函数，
    保证日志写盘失败不会传播到帧处理等关键路径。

    Args:
        name: logger 名称（通常传 __name__）。
        log_level / log_file: 仅首次创建时生效。

    Returns:
        SafeLogger 实例，API 与 logging.Logger 兼容（debug/info/warning/error 等）。
    """
    return SafeLogger(get_logger(name, log_level, log_file))