"""
验证目标实体类
定义经过身份验证的目标数据结构
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List
from enum import Enum
import numpy as np
from datetime import datetime
from .track import Track


class VerificationStatus(Enum):
    """验证状态枚举"""
    UNKNOWN = "unknown"  # 未知
    PENDING = "pending"  # 待验证
    VERIFIED = "verified"  # 已验证
    REJECTED = "rejected"  # 已拒绝
    SUSPICIOUS = "suspicious"  # 可疑


class DecisionColor(Enum):
    """决策颜色枚举"""
    GREEN = "green"  # 绿色 - 已授权
    YELLOW = "yellow"  # 黄色 - 未知
    RED = "red"  # 红色 - 非法入侵


@dataclass
class VerificationResult:
    """验证结果类"""
    identity: Optional[str] = None  # 身份标识
    confidence: float = 0.0  # 置信度
    status: VerificationStatus = VerificationStatus.UNKNOWN  # 验证状态
    decision: DecisionColor = DecisionColor.YELLOW  # 决策颜色
    details: Dict[str, any] = field(default_factory=dict)  # 详细信息
    timestamp: float = 0.0  # 验证时间戳

    def is_verified(self) -> bool:
        """是否已验证"""
        return self.status == VerificationStatus.VERIFIED

    def is_rejected(self) -> bool:
        """是否已拒绝"""
        return self.status == VerificationStatus.REJECTED

    def is_authorized(self) -> bool:
        """是否已授权"""
        return self.decision == DecisionColor.GREEN

    def is_intruder(self) -> bool:
        """是否为非法入侵者"""
        return self.decision == DecisionColor.RED


@dataclass
class VerifiedTarget:
    """验证目标类"""
    target_id: str  # 目标ID
    track: Track  # 关联的追踪目标
    verification: VerificationResult  # 验证结果
    whitelist_match: Optional[str] = None  # 白名单匹配项
    alert_triggered: bool = False  # 是否触发报警
    session_start: float = 0.0  # 会话开始时间
    session_end: Optional[float] = None  # 会话结束时间

    def update_verification(self, verification: VerificationResult):
        """
        更新验证结果

        Args:
            verification: 新的验证结果
        """
        self.verification = verification
        self.alert_triggered = verification.decision == DecisionColor.RED

        # 如果验证为授权用户，更新白名单匹配
        if verification.is_verified() and verification.identity:
            self.whitelist_match = verification.identity

    def end_session(self):
        """结束会话"""
        if self.session_end is None:
            self.session_end = datetime.now().timestamp()

    def get_session_duration(self) -> float:
        """获取会话持续时间"""
        end_time = self.session_end or datetime.now().timestamp()
        return end_time - self.session_start

    def get_feature_summary(self) -> Dict[str, any]:
        """
        获取特征摘要

        Returns:
            特征摘要字典
        """
        summary = {
            "target_id": self.target_id,
            "track_id": self.track.track_id,
            "identity": self.verification.identity,
            "status": self.verification.status.value,
            "confidence": self.verification.confidence,
            "decision": self.verification.decision.value,
            "session_duration": self.get_session_duration(),
            "detection_count": len(self.track.detections),
            "trajectory_points": len(self.track.trajectory)
        }

        # 添加模态特征摘要
        for feature_key in self.track.features.keys():
            history = self.track.get_feature_history(feature_key)
            if history:
                summary[f"{feature_key}_count"] = len(history)

        return summary