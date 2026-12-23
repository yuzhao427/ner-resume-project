"""数据加载与 BIO 标注转换模块。

功能：
1. 加载带字符级实体标注的简历数据集与实体词典；
2. 将实体跨度转换为 BIO 序列标注格式，便于对接 BERT-CRF 等预训练模型训练；
3. 提供 BIO 序列回转实体的函数，用于模型预测结果解码。
"""

import json
from pathlib import Path
from typing import Any, Dict, List

from .config import ENTITY_TYPES as DEFAULT_ENTITY_TYPES


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_resumes(path: Path, entity_types: List[str] = None) -> List[Dict[str, Any]]:
    """加载带标注的领域数据（简历或电子病历）；校验每条标注偏移与实体类型。"""
    valid_types = entity_types or DEFAULT_ENTITY_TYPES
    data = load_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"数据集为空或格式错误：{path}")
    for item in data:
        for ent in item["entities"]:
            text = item["text"][ent["start"] : ent["end"]]
            if text != ent["text"]:
                raise ValueError(f"标注偏移不一致：{item['id']} {ent}")
            if ent["type"] not in valid_types:
                raise ValueError(f"未知实体类型：{ent['type']}")
    return data


def load_lexicon(path: Path) -> Dict[str, List[str]]:
    """加载实体词典。"""
    return load_json(path)


def to_bio(text: str, entities: List[Dict[str, Any]]) -> List[str]:
    """将字符级实体跨度转换为 BIO 标签序列（按字符切分）。

    例如 "张伟" 标注为 NAME -> ["B-NAME", "I-NAME"]。
    """
    labels = ["O"] * len(text)
    # 按长度降序填充，保证更长实体优先
    for ent in sorted(entities, key=lambda x: x["end"] - x["start"], reverse=True):
        etype = ent["type"]
        for i in range(ent["start"], ent["end"]):
            labels[i] = ("B-" if i == ent["start"] else "I-") + etype
    return labels


def bio_to_entities(text: str, labels: List[str]) -> List[Dict[str, Any]]:
    """将 BIO 标签序列解码为实体跨度列表。"""
    entities: List[Dict[str, Any]] = []
    start, etype = None, None
    for i, tag in enumerate(labels + ["O"]):
        if tag.startswith("B-"):
            if start is not None:
                entities.append({"start": start, "end": i, "text": text[start:i], "type": etype})
            start, etype = i, tag[2:]
        elif tag.startswith("I-") and start is not None and tag[2:] == etype:
            continue
        else:
            if start is not None:
                entities.append({"start": start, "end": i, "text": text[start:i], "type": etype})
            start, etype = None, None
    return entities
