"""跨模态权重驱动剪枝（Task 3.1 — 级联检索 Step 2）。

技术路线 §10：按当前融合权重对模态排序，用高权重/低成本模态候选做交集剪枝。
最终产出 ≤20 人的短名单，供后续共识精排。
"""
from __future__ import annotations


def prune_by_fusion_weights(
    modality_candidates: dict[str, list[str]],
    fusion_weights: dict[str, float],
    modality_order: list[str] | None = None,
    max_shortlist: int = 20,
) -> list[str]:
    """权重驱动交叉剪枝。

    算法：
      1. 按融合权重降序排列模态（高权重模态优先）。
      2. 以最高权重模态的候选列表为起点。
      3. 依次与下一模态做交集：
         - 交集人数 ≥ 1 → 保留交集
         - 交集为空 → 保留并集（限定 max_shortlist）
      4. 截断到 max_shortlist。

    Args:
        modality_candidates: {modality: [person_id, ...]} 各模态 HNSW top-K 结果。
        fusion_weights: {modality: weight} 当前帧融合权重（来自 FusionScorer）。
        modality_order: 可选的模态处理顺序，None 时按权重降序。
        max_shortlist: 短名单最大人数。

    Returns:
        剪枝后的 person_id 列表，长度 ≤ max_shortlist。
    """
    if not modality_candidates:
        return []

    # 1) 排序：权重高的模态优先
    if modality_order is None:
        modality_order = sorted(
            fusion_weights.keys(),
            key=lambda m: fusion_weights.get(m, 0.0),
            reverse=True,
        )
    # 只保留有候选的模态
    active_modalities = [m for m in modality_order if m in modality_candidates]

    if not active_modalities:
        return []

    # 2) 以最高权重模态的候选为种子
    first_mod = active_modalities[0]
    shortlist = list(modality_candidates[first_mod])

    # 3) 依次与其余模态做交集/并集
    for mod in active_modalities[1:]:
        candidates = set(modality_candidates[mod])
        current = set(shortlist)
        intersection = current & candidates

        if len(intersection) >= 1:
            # 有交集 → 保留交集
            shortlist = list(intersection)
        else:
            # 无交集 → 并集（但限定 max_shortlist）
            union = list(current | candidates)
            # 按原顺序保持：先保留已有 shortlist 中的，再追加新候选
            new_candidates = [p for p in union if p not in current]
            shortlist = shortlist + new_candidates

        # 截断
        if len(shortlist) > max_shortlist:
            shortlist = shortlist[:max_shortlist]

    # 4) 最终截断
    return shortlist[:max_shortlist]


__all__ = ["prune_by_fusion_weights"]
