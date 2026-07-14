"""白名单级联检索管理（Task 3.1）。

技术路线 §10 核心创新：HNSW + 原型聚合 + 权重剪枝 + 共识精排。

对外暴露：
    WhitelistMatcher    总编排器，实现 best_match(track_id) 四级联检索
    PrototypeAggregator K-Means 原型聚合
    ModalityHNSWIndex   分模态 HNSW 近似最近邻索引
    ConsensusReranker   步态共识投票精排
"""
from src.business.whitelist_management.prototype_aggregator import PrototypeAggregator
from src.business.whitelist_management.hnsw_index import ModalityHNSWIndex
from src.business.whitelist_management.cross_modal_pruner import prune_by_fusion_weights
from src.business.whitelist_management.consensus_reranker import ConsensusReranker
from src.business.whitelist_management.matcher import WhitelistMatcher

__all__ = [
    "WhitelistMatcher",
    "PrototypeAggregator",
    "ModalityHNSWIndex",
    "ConsensusReranker",
    "prune_by_fusion_weights",
]
