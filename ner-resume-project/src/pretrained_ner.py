"""预训练领域 NER 模型接入与「模型 + 规则」融合模块。

本模块加载 ModelScope 上已训练好的中文领域 NER 模型（非本组训练）：
- 简历：iic/nlp_lstm_named-entity-recognition_chinese-resume（char-BiLSTM-CRF，
  在公开 Resume 数据集上 F1=94.18%，标签 NAME/ORG/TITLE/EDU/LOC/PRO/CONT/RACE）
- 病历：iic/nlp_raner_named-entity-recognition_chinese-base-cmeee（StructBERT-CRF，
  在 CMeEE 医疗数据集上 F1=68.97%，标签 bod/dep/dis/dru/equ/ite/mic/pro/sym）

本组贡献在于：
1. 将领域模型的 BIOES 标签体系映射到本项目的实体类别；
2. 修正简历 BiLSTM 模型因 [CLS] 占位导致的 +1 字符偏移；
3. 提出 HybridNER 融合策略——以预训练模型为主，规则补齐模型不覆盖的
   电话/邮箱/时间/技能/剂量等类别，并处理重叠消解。
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import ROOT_DIR
from .ner import DURATION_SUFFIX, EnhancedNER, _overlap, normalize_text

logging.getLogger("modelscope").setLevel(logging.ERROR)

MODELS_DIR = ROOT_DIR / "models"

MODEL_IDS = {
    "resume": "iic/nlp_lstm_named-entity-recognition_chinese-resume",
    "medical": "iic/nlp_raner_named-entity-recognition_chinese-base-cmeee",
}

# 领域模型原始标签 -> 本项目实体类别（未列出的标签直接丢弃）
LABEL_MAP = {
    "resume": {
        "NAME": "NAME",
        "EDU": "EDU",
        "TITLE": "TITLE",
        "LOC": "LOCATION",
        "ORG": "ORG",  # 需按上下文二次判定为 SCHOOL 或 COMPANY
    },
    "medical": {
        "dep": "DEPARTMENT",
        "dis": "DISEASE",
        "sym": "SYMPTOM",
        "dru": "DRUG",
        "ite": "EXAM",
    },
}

# 模型输出中可直接采信的实体类别；其余类别由规则补齐
MODEL_COVERED = {
    "resume": {"NAME", "EDU", "TITLE", "LOCATION", "SCHOOL", "COMPANY"},
    "medical": {"DEPARTMENT", "DISEASE", "SYMPTOM", "DRUG", "EXAM"},
}

PAT_EDU_LINE = re.compile(r"教育经历|就读于|毕业院校")
PAT_WORK_LINE = re.compile(r"工作经历|任职于|就职于|加入")

_PIPELINE_CACHE: Dict[str, Any] = {}


def _silence_modelscope() -> None:
    """抑制 ModelScope 推理时的 INFO/WARNING 日志噪音，保留错误信息。"""
    for name in ("modelscope", "modelscope_hub"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.ERROR)
        for handler in lg.handlers:
            handler.setLevel(logging.ERROR)


def _load_pipeline(domain: str, model_dir: Optional[Path] = None):
    """加载并缓存指定领域的 ModelScope NER pipeline。"""
    if domain in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[domain]
    try:
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        # modelscope 导入时会把自身 logger 重设为 INFO，需在构建 pipeline 前静默
        logging.getLogger("modelscope").setLevel(logging.ERROR)
    except ImportError as exc:
        raise ImportError(
            "使用预训练模型需安装依赖：pip install torch transformers modelscope "
            "datasets==3.6.0 addict simplejson sortedcontainers Pillow"
        ) from exc

    path = Path(model_dir) if model_dir else MODELS_DIR / domain
    if not (path / "pytorch_model.bin").exists():
        raise FileNotFoundError(
            f"未找到 {domain} 领域预训练模型：{path}\n"
            f"请先执行：python scripts/download_models.py --domain {domain}"
        )
    # 使用绝对路径，避免相对路径被误判为 ModelScope Hub 模型 ID
    pipe = pipeline(Tasks.named_entity_recognition, str(path.resolve()))
    _silence_modelscope()
    import warnings

    warnings.filterwarnings("ignore", message="The `device` argument is deprecated")
    _PIPELINE_CACHE[domain] = pipe
    return pipe


def _trim_punctuation(text: str, start: int, end: int) -> Tuple[int, int, str]:
    """裁掉模型预测跨度首尾的标点，返回规范化后的 (start, end, span)。"""
    while start < end and text[start] in "，。；;、｜|,.:：）)】]":
        start += 1
    while end > start and text[end - 1] in "，。；;、｜|,.:：）)】]":
        end -= 1
    return start, end, text[start:end]


class PretrainedNER:
    """加载现成中文领域预训练 NER 模型，输出与规则识别器一致的实体格式。"""

    def __init__(self, domain: str = "resume", model_dir: Optional[Path] = None):
        if domain not in MODEL_IDS:
            raise ValueError(f"未知领域：{domain}，可选：{list(MODEL_IDS)}")
        self.domain = domain
        self.model_dir = model_dir
        self.model_id = MODEL_IDS[domain]
        self.pipeline = None

    def fit(self) -> "PretrainedNER":
        """懒加载模型权重（首次调用时下载或读取本地缓存）。"""
        self.pipeline = _load_pipeline(self.domain, self.model_dir)
        return self

    def _resolve_org(self, text: str, span: str, start: int) -> str:
        """把简历模型的 ORG 按最近的上下文触发词细分为 SCHOOL / COMPANY。"""
        if any(k in span for k in ("大学", "学院", "学校")):
            return "SCHOOL"
        prefix = text[:start]
        edu_pos = [m.end() for m in PAT_EDU_LINE.finditer(prefix)]
        work_pos = [m.end() for m in PAT_WORK_LINE.finditer(prefix)]
        if edu_pos or work_pos:
            return "SCHOOL" if (edu_pos and edu_pos[-1] >= (work_pos[-1] if work_pos else -1)) else "COMPANY"
        return "COMPANY"

    def recognize(self, text: str) -> List[Dict[str, Any]]:
        """对单段文本做模型推理，归一化为 [{'start','end','text','type'}]。"""
        text = normalize_text(text)
        if not text.strip():
            return []
        if self.pipeline is None:
            self.fit()
        _silence_modelscope()
        raw = self.pipeline(text).get("output", [])
        label_map = LABEL_MAP[self.domain]
        # 简历 BiLSTM 模型的 NLPTokenizerForLSTM 会前置 [CLS]，
        # 但 pipeline 的偏移映射未扣减该占位，导致整体 +1；裁剪标点后回退 1 位。
        offset_shift = 1 if self.domain == "resume" else 0

        entities: List[Dict[str, Any]] = []
        for item in raw:
            etype = label_map.get(item["type"])
            if etype is None:
                continue
            if float(item.get("prob", 1.0)) < 0.05:
                continue
            start = int(item["start"]) - offset_shift
            end = int(item["end"]) - offset_shift
            if start < 0 or end > len(text) or start >= end:
                continue
            start, end, span = _trim_punctuation(text, start, end)
            if not span:
                continue
            # 清洗跨字段/跨行误判：结构化简历与病历中不应出现这些符号
            if any(ch in span for ch in ("@", "｜", "|", "\n", "：", ":", "http")):
                continue
            if len(span) > 14:
                continue
            if etype == "ORG":
                etype = self._resolve_org(text, span, start)
            if etype in {"SYMPTOM", "DISEASE", "DRUG"}:
                cleaned = DURATION_SUFFIX.sub("", span).strip()
                if cleaned and cleaned != span:
                    pos = text.find(cleaned, start, start + len(span) + 1)
                    if pos >= 0:
                        start, end, span = pos, pos + len(cleaned), cleaned
            entities.append({"start": start, "end": end, "text": span, "type": etype})

        # 同类重叠去重：优先保留更长的预测
        entities.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
        accepted: List[Dict[str, Any]] = []
        for ent in entities:
            if any(_overlap((ent["start"], ent["end"]), (a["start"], a["end"])) for a in accepted):
                continue
            accepted.append(ent)
        accepted.sort(key=lambda x: (x["start"], x["end"]))
        return accepted


class HybridNER:
    """预训练模型 + 领域规则融合识别器（本组最终方案）。

    策略：
    1. 预训练模型负责语义实体（学校/公司/职位/学历/姓名/症状/疾病/科室/药品/检查）；
    2. 规则补齐模型不覆盖的格式类与结构化字段（电话/邮箱/时间/技能/城市/年龄/剂量），
       以及模型在该类别上完全漏检时作为兜底；
    3. 两者结果做重叠消解，模型结果优先。
    """

    def __init__(self, domain: str, lexicon: Dict[str, List[str]], model_dir: Optional[Path] = None):
        self.domain = domain
        self.pretrained = PretrainedNER(domain, model_dir=model_dir)
        self.rule_fallback = EnhancedNER(lexicon, domain=domain)

    def fit(self) -> "HybridNER":
        self.pretrained.fit()
        return self

    def recognize(self, text: str) -> List[Dict[str, Any]]:
        """按「规则高置信字段 > 预训练模型 > 词典兜底」的优先级融合。"""
        text = normalize_text(text)
        model_ents = self.pretrained.recognize(text)
        rule = self.rule_fallback
        rule_high = rule._context_candidates(text) + rule._regex_candidates(text)
        rule_lex = rule._lexicon_candidates(text)

        # 模型预测与词典候选同级竞争、按长度优先：
        # 既能让模型补出词典外新词，又能避免模型把词典中的完整术语截短
        # （如「血常规检查」被模型误截为「血常规」）。
        candidates: List[Dict[str, Any]] = []
        for priority, group in [(3, rule_high), (2, model_ents + rule_lex)]:
            for ent in group:
                candidates.append({**ent, "_priority": priority})

        candidates.sort(key=lambda x: (-x["_priority"], -(x["end"] - x["start"]), x["start"]))
        accepted: List[Dict[str, Any]] = []
        occupied: List[Tuple[int, int]] = []
        for ent in candidates:
            span = (ent["start"], ent["end"])
            if any(_overlap(span, o) for o in occupied):
                continue
            occupied.append(span)
            accepted.append({k: v for k, v in ent.items() if not k.startswith("_")})

        accepted.sort(key=lambda x: (x["start"], x["end"]))
        return accepted
