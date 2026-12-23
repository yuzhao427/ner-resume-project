"""评测模块：实体级严格匹配（strict）计算 Precision / Recall / F1。

指标定义：
- 一个预测实体视为正确，当且仅当「实体类型 + 起始位置 + 结束位置」与某个真实实体完全一致；
- 按实体类型分别统计 P/R/F1，并给出宏平均（Macro-F1）与微平均（Micro-F1）。
"""

import json
from typing import Any, Dict, List, Tuple

from .config import ENTITY_TYPES, MATCHING_MODE, RESULTS_DIR


def span_key(ent: Dict[str, Any]) -> Tuple[int, int, str]:
    """生成严格匹配键：(start, end, type)。"""
    return (ent["start"], ent["end"], ent["type"])


def prf(tp: int, pred_n: int, gold_n: int) -> Tuple[float, float, float]:
    p = tp / pred_n if pred_n else 0.0
    r = tp / gold_n if gold_n else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def evaluate_dataset(
    recognizer: Any,
    samples: List[Dict[str, Any]],
    entity_types: List[str] = None,
) -> Dict[str, Any]:
    """在整份数据集上运行识别器并汇总指标（支持按领域传入实体类别）。"""
    types = entity_types or ENTITY_TYPES
    tp_total = pred_total = gold_total = 0
    per_type = {
        t: {"tp": 0, "pred": 0, "gold": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        for t in types
    }
    details: List[Dict[str, Any]] = []

    for sample in samples:
        gold = [span_key(e) for e in sample["entities"]]
        pred = [span_key(e) for e in recognizer.recognize(sample["text"])]
        gold_set, pred_set = set(gold), set(pred)
        hit = gold_set & pred_set
        tp_total += len(hit)
        pred_total += len(pred_set)
        gold_total += len(gold_set)
        details.append(
            {
                "id": sample["id"],
                "gold_count": len(gold_set),
                "pred_count": len(pred_set),
                "tp": len(hit),
                "missed": sorted(gold_set - pred_set),
                "false_positive": sorted(pred_set - gold_set),
            }
        )
        for _, _, etype in hit:
            per_type[etype]["tp"] += 1
        for _, _, etype in pred_set:
            per_type[etype]["pred"] += 1
        for _, _, etype in gold_set:
            per_type[etype]["gold"] += 1

    p, r, f1 = prf(tp_total, pred_total, gold_total)
    type_f1 = []
    for etype, stat in per_type.items():
        tp, pred_n, gold_n = stat["tp"], stat["pred"], stat["gold"]
        stat["precision"], stat["recall"], stat["f1"] = prf(tp, pred_n, gold_n)
        if gold_n > 0:
            type_f1.append(stat["f1"])

    return {
        "matching_mode": MATCHING_MODE,
        "num_samples": len(samples),
        "total_gold": gold_total,
        "total_pred": pred_total,
        "total_tp": tp_total,
        "micro_precision": p,
        "micro_recall": r,
        "micro_f1": f1,
        "macro_f1": round(sum(type_f1) / len(type_f1), 4) if type_f1 else 0.0,
        "per_type": per_type,
        "details": details,
    }


def save_results(metrics: Dict[str, Any], filename: str) -> Any:
    """导出实验结果到 experiments/results/。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return path
