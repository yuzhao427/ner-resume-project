"""全局配置：读取根目录 config.json，支持简历 / 医疗电子病历双领域切换。"""

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """加载配置文件；文件不存在时抛出明确错误。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到配置文件：{path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


_CFG = load_config()

PROJECT_NAME = _CFG["project"]["name"]
ACTIVE_DOMAIN = _CFG["active_domain"]
DOMAINS = _CFG["domains"]
RESULTS_DIR = ROOT_DIR / _CFG["paths"]["results_dir"]
OUTPUT_DIR = ROOT_DIR / _CFG["paths"]["output_dir"]
MODEL_CFG = _CFG["model"]
MATCHING_MODE = _CFG["evaluation"]["matching_mode"]

# 向后兼容默认领域（简历）的常量
ENTITY_TYPES: List[str] = DOMAINS["resume"]["entity_types"]
RESUMES_PATH = ROOT_DIR / DOMAINS["resume"]["data_path"]
LEXICON_PATH = ROOT_DIR / DOMAINS["resume"]["lexicon_path"]


def get_domain_config(domain: str = None) -> Dict[str, Any]:
    """返回指定领域的完整配置（路径均为绝对路径）。

    Args:
        domain: "resume" 或 "medical"，省略时使用 config.json 中的 active_domain。
    """
    name = domain or ACTIVE_DOMAIN
    if name not in DOMAINS:
        raise ValueError(f"未知领域：{name}，可选：{list(DOMAINS.keys())}")
    d = DOMAINS[name]
    return {
        "name": name,
        "label": d["label"],
        "data_path": ROOT_DIR / d["data_path"],
        "lexicon_path": ROOT_DIR / d["lexicon_path"],
        "entity_types": d["entity_types"],
        "extractor": d["extractor"],
    }
