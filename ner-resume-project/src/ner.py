"""中文命名实体识别模块：双领域（简历 / 医疗电子病历）可配置识别器。

本组方案设计：
- Baseline（RuleBasedNER）：正则 + 词典简单首次匹配，作为对照基线；
- Enhanced（EnhancedNER）：上下文触发词 + 词典最长匹配 + 优先级重叠消解，
  解决短实体嵌套在长实体内部导致的误识别（如「南京」落入「南京大学」、
  「胃炎」落入「慢性胃炎」），并利用领域触发词识别词典外新实体；
- 预训练模型与融合方案：见 src/pretrained_ner.py（PretrainedNER / HybridNER）。
"""

import re
from typing import Any, Dict, List, Optional, Tuple

PAT_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
PAT_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PAT_TIME = re.compile(
    r"(?:(?:19|20)\d{2}(?:年\d{1,2}月(?:\d{1,2}日)?)?)\s*"
    r"(?:[-~至到]\s*(?:(?:19|20)\d{2}(?:年\d{1,2}月(?:\d{1,2}日)?)?|今|至今|present))?"
)
PAT_AGE = re.compile(r"(?<!\d)(\d{1,3}岁)")
PAT_NAME = re.compile(r"姓名[：:]\s*([\u4e00-\u9fff]{2,4})")

# 简历领域上下文触发词
PAT_SCHOOL_CTX = re.compile(r"就读于([^，。；\n]+?大学)")
PAT_COMPANY_CTX = re.compile(r"(?:任职于|就职于|加入)([^，。；\n]+)")
PAT_TITLE_CTX = re.compile(r"担任([^，。；\n]+)")
PAT_LOCATION_CTX = re.compile(r"意向城市[：:]\s*([^｜|\n\r\\]{1,20})")
PAT_SKILL_LINE = re.compile(r"技能[：:]\s*([^\n]+)")

# 医疗电子病历领域上下文触发词
PAT_DEPARTMENT_CTX = re.compile(r"科室[：:]\s*([^｜|\n\r\\]{1,20})")
PAT_CHIEF_COMPLAINT = re.compile(r"主诉[：:]\s*([^。\n]+)")
PAT_DIAGNOSIS = re.compile(r"诊断[：:]\s*([^。\n]+)")


def normalize_text(text: str) -> str:
    """把 JSON 复制带来的字面转义符 \\n / \\r / \\t 还原为真实字符。

    场景：从 JSON 文件或网页复制简历/病历时，换行常以字面 '\\n' 形式粘贴，
    若不还原，上下文规则会把整段文本吞进单个实体。
    """
    return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    """判断两个字符跨度是否重叠。"""
    return a[0] < b[1] and b[0] < a[1]


DURATION_SUFFIX = re.compile(r"(?:[一二两三四五六七八九十]+|\d+)(?:天|周|个月|年|小时)$")


def _clean_token(value: str) -> str:
    """清理上下文切分出的片段：去标点与「两天/一周」等病程后缀。"""
    value = value.strip().rstrip("。；;，,、")
    return DURATION_SUFFIX.sub("", value).strip()


def _add_entity(
    out: List[Dict[str, Any]], text: str, pos: int, value: str, etype: str
) -> None:
    value = value.strip()
    if not value:
        return
    start = text.find(value, pos, pos + len(value) + 3)
    if start < 0:
        return
    out.append({"start": start, "end": start + len(value), "text": value, "type": etype})


def _add_split_tokens(
    out: List[Dict[str, Any]], text: str, start: int, raw: str, etype: str
) -> None:
    """按分隔符切分一行上下文并逐个定位真实字符偏移。"""
    cursor = start
    for token in re.split(r"[、，,；;]|和", raw):
        token = _clean_token(token)
        if not token:
            continue
        pos = text.find(token, cursor)
        if pos >= 0:
            out.append({"start": pos, "end": pos + len(token), "text": token, "type": etype})
            cursor = pos + len(token)


class RuleBasedNER:
    """基线识别器：正则抽取通用实体 + 词典首次匹配（不做重叠消解）。"""

    def __init__(self, lexicon: Dict[str, List[str]], domain: str = "resume"):
        self.lexicon = lexicon
        self.domain = domain

    def fit(self, lexicon: Optional[Dict[str, List[str]]] = None) -> "RuleBasedNER":
        if lexicon is not None:
            self.lexicon = lexicon
        return self

    def recognize(self, text: str) -> List[Dict[str, Any]]:
        text = normalize_text(text)
        entities: List[Dict[str, Any]] = []
        for pattern, etype in [
            (PAT_PHONE, "PHONE"),
            (PAT_EMAIL, "EMAIL"),
            (PAT_TIME, "TIME"),
            (PAT_AGE, "AGE"),
            (PAT_NAME, "NAME"),
        ]:
            for m in pattern.finditer(text):
                value = m.group(1) if etype in {"NAME", "AGE"} else m.group(0)
                pos = m.start(1) if etype in {"NAME", "AGE"} else m.start()
                entities.append({"start": pos, "end": pos + len(value), "text": value, "type": etype})

        # 词典简单匹配：每种类型的每个词只取首次出现，不消解重叠
        for etype, words in self.lexicon.items():
            for word in words:
                pos = text.find(word)
                if pos >= 0:
                    entities.append({"start": pos, "end": pos + len(word), "text": word, "type": etype})

        entities.sort(key=lambda x: (x["start"], x["end"]))
        return entities


class EnhancedNER:
    """增强识别器：领域上下文触发词 + 词典最长匹配 + 优先级重叠消解。"""

    def __init__(self, lexicon: Dict[str, List[str]], domain: str = "resume"):
        self.lexicon = lexicon
        self.domain = domain
        self._rebuild()

    def _rebuild(self) -> None:
        self.lexicon_entries: List[Tuple[str, str]] = sorted(
            ((word, etype) for etype, words in self.lexicon.items() for word in words),
            key=lambda x: -len(x[0]),
        )

    def fit(self, lexicon: Optional[Dict[str, List[str]]] = None) -> "EnhancedNER":
        if lexicon is not None:
            self.lexicon = lexicon
            self._rebuild()
        return self

    def _resume_context(self, text: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in PAT_SCHOOL_CTX.finditer(text):
            _add_entity(out, text, m.start(1), m.group(1), "SCHOOL")
        for m in PAT_COMPANY_CTX.finditer(text):
            _add_entity(out, text, m.start(1), m.group(1), "COMPANY")
        for m in PAT_TITLE_CTX.finditer(text):
            _add_entity(out, text, m.start(1), m.group(1), "TITLE")
        for m in PAT_LOCATION_CTX.finditer(text):
            _add_entity(out, text, m.start(1), m.group(1), "LOCATION")
        for m in PAT_SKILL_LINE.finditer(text):
            _add_split_tokens(out, text, m.start(1), m.group(1), "SKILL")
        return out

    def _medical_context(self, text: str) -> List[Dict[str, Any]]:
        """从主诉/诊断等触发词中抽取实体，具备识别词典外新症状、新疾病的能力。"""
        out: List[Dict[str, Any]] = []
        for m in PAT_DEPARTMENT_CTX.finditer(text):
            _add_entity(out, text, m.start(1), m.group(1), "DEPARTMENT")
        for m in PAT_CHIEF_COMPLAINT.finditer(text):
            _add_split_tokens(out, text, m.start(1), m.group(1), "SYMPTOM")
        for m in PAT_DIAGNOSIS.finditer(text):
            _add_split_tokens(out, text, m.start(1), m.group(1), "DISEASE")
        return out

    def _context_candidates(self, text: str) -> List[Dict[str, Any]]:
        if self.domain == "medical":
            return self._medical_context(text)
        return self._resume_context(text)

    def _regex_candidates(self, text: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for pattern, etype in [
            (PAT_PHONE, "PHONE"),
            (PAT_EMAIL, "EMAIL"),
            (PAT_NAME, "NAME"),
            (PAT_AGE, "AGE"),
            (PAT_TIME, "TIME"),
        ]:
            for m in pattern.finditer(text):
                value = m.group(1) if etype in {"NAME", "AGE"} else m.group(0)
                pos = m.start(1) if etype in {"NAME", "AGE"} else m.start()
                out.append({"start": pos, "end": pos + len(value), "text": value, "type": etype})
        return out

    def _lexicon_candidates(self, text: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for word, etype in self.lexicon_entries:
            start = 0
            while True:
                pos = text.find(word, start)
                if pos < 0:
                    break
                out.append({"start": pos, "end": pos + len(word), "text": word, "type": etype})
                start = pos + 1
        return out

    def recognize(self, text: str) -> List[Dict[str, Any]]:
        text = normalize_text(text)
        candidates: List[Dict[str, Any]] = []
        for priority, group in [
            (3, self._context_candidates(text)),
            (2, self._regex_candidates(text)),
            (1, self._lexicon_candidates(text)),
        ]:
            for ent in group:
                candidates.append({**ent, "_priority": priority})

        # 优先级降序、长度降序贪心消解重叠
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
