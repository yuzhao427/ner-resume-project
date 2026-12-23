"""结构化信息抽取模块：将 NER 结果按领域聚合为结构化 JSON。

- ResumeExtractor：简历 → 基本信息 / 教育经历 / 工作经历 / 技能清单
- MedicalRecordExtractor：电子病历 → 患者信息 / 主诉症状 / 诊断 / 检查 / 处方
"""

from typing import Any, Dict, List

from .config import ENTITY_TYPES
from .ner import normalize_text


class ResumeExtractor:
    """将识别出的实体按类型与上下文关系组装为结构化简历。"""

    def extract(self, text: str, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        text = normalize_text(text)
        by_type: Dict[str, List[Dict[str, Any]]] = {t: [] for t in ENTITY_TYPES}
        for ent in entities:
            if ent["type"] in by_type:
                by_type[ent["type"]].append(ent)

        education: List[Dict[str, Any]] = []
        work: List[Dict[str, Any]] = []

        # 逐行维护字符偏移，避免用 text.find(line) 匹配重复行时定位错误
        offset = 0
        for line in text.splitlines():
            line_start, line_end = offset, offset + len(line)
            offset = line_end + 1  # +1 跳过换行符
            line_ents = [e for e in entities if e["start"] >= line_start and e["end"] <= line_end]
            if "教育经历" in line:
                schools = [e["text"] for e in line_ents if e["type"] == "SCHOOL"]
                degrees = [e["text"] for e in line_ents if e["type"] == "EDU"]
                times = [e["text"] for e in line_ents if e["type"] == "TIME"]
                for i, school in enumerate(schools):
                    education.append(
                        {
                            "school": school,
                            "degree": degrees[i] if i < len(degrees) else "",
                            "time": times[i] if i < len(times) else "",
                        }
                    )
            if "工作经历" in line:
                companies = [e for e in line_ents if e["type"] == "COMPANY"]
                titles = [e["text"] for e in line_ents if e["type"] == "TITLE"]
                times = [e["text"] for e in line_ents if e["type"] == "TIME"]
                for i, comp in enumerate(companies):
                    # 取该公司之后最近的职位
                    following = [t for t in titles if any(e["start"] > comp["end"] and e["text"] == t for e in line_ents)]
                    work.append(
                        {
                            "company": comp["text"],
                            "title": following[i] if i < len(following) else (titles[i] if i < len(titles) else ""),
                            "time": times[i] if i < len(times) else "",
                        }
                    )

        skills: List[str] = []
        for e in by_type["SKILL"]:
            if e["text"] not in skills:
                skills.append(e["text"])

        return {
            "name": by_type["NAME"][0]["text"] if by_type["NAME"] else "",
            "phone": by_type["PHONE"][0]["text"] if by_type["PHONE"] else "",
            "email": by_type["EMAIL"][0]["text"] if by_type["EMAIL"] else "",
            "location": by_type["LOCATION"][0]["text"] if by_type["LOCATION"] else "",
            "education": education,
            "work_experience": work,
            "skills": skills,
            "entity_count": len(entities),
        }


class MedicalRecordExtractor:
    """将电子病历实体聚合为结构化就诊记录。"""

    def extract(self, text: str, entities: List[Dict[str, Any]]) -> Dict[str, Any]:
        text = normalize_text(text)

        def collect(etype: str) -> List[str]:
            seen: List[str] = []
            for e in entities:
                if e["type"] == etype and e["text"] not in seen:
                    seen.append(e["text"])
            return seen

        # 药品与剂量按出现顺序配对
        drugs = [e for e in entities if e["type"] == "DRUG"]
        dosages = [e for e in entities if e["type"] == "DOSAGE"]
        prescriptions = []
        for i, drug in enumerate(drugs):
            next_dosage = next((d["text"] for d in dosages if d["start"] > drug["end"]), None)
            prescriptions.append(
                {"drug": drug["text"], "dosage": next_dosage or (dosages[i]["text"] if i < len(dosages) else "")}
            )

        return {
            "patient_name": collect("NAME")[0] if collect("NAME") else "",
            "age": collect("AGE")[0] if collect("AGE") else "",
            "visit_time": collect("TIME")[0] if collect("TIME") else "",
            "department": collect("DEPARTMENT")[0] if collect("DEPARTMENT") else "",
            "symptoms": collect("SYMPTOM"),
            "diagnoses": collect("DISEASE"),
            "examinations": collect("EXAM"),
            "prescriptions": prescriptions,
            "entity_count": len(entities),
        }


def build_extractor(name: str):
    """按领域名称构造对应的结构化抽取器。"""
    mapping = {"ResumeExtractor": ResumeExtractor, "MedicalRecordExtractor": MedicalRecordExtractor}
    if name not in mapping:
        raise ValueError(f"未知抽取器：{name}")
    return mapping[name]()
