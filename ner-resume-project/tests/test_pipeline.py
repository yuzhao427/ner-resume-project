"""最小自动化测试：验证双领域配置、BIO 转换、识别效果与结构化输出。"""

import pytest

from src.config import DOMAINS, get_domain_config, load_config
from src.data_loader import bio_to_entities, load_lexicon, load_resumes, to_bio
from src.evaluator import evaluate_dataset
from src.extractor import build_extractor
from src.ner import EnhancedNER, RuleBasedNER


def test_config():
    cfg = load_config()
    assert cfg["project"]["name"] == "chinese-domain-ner"
    assert set(DOMAINS.keys()) == {"resume", "medical"}
    assert get_domain_config("medical")["label"] == "医疗电子病历实体抽取"
    with pytest.raises(ValueError):
        get_domain_config("unknown")


@pytest.mark.parametrize("domain", ["resume", "medical"])
def test_bio_roundtrip(domain):
    cfg = get_domain_config(domain)
    samples = load_resumes(cfg["data_path"], cfg["entity_types"])
    s = samples[0]
    labels = to_bio(s["text"], s["entities"])
    assert len(labels) == len(s["text"])
    decoded = bio_to_entities(s["text"], labels)
    assert {(e["start"], e["end"], e["type"]) for e in decoded} == {
        (e["start"], e["end"], e["type"]) for e in s["entities"]
    }


@pytest.mark.parametrize("domain", ["resume", "medical"])
def test_enhanced_ner_matches_gold(domain):
    cfg = get_domain_config(domain)
    samples = load_resumes(cfg["data_path"], cfg["entity_types"])
    lexicon = load_lexicon(cfg["lexicon_path"])
    rec = EnhancedNER(lexicon, domain=domain).fit()
    m = evaluate_dataset(rec, samples, entity_types=cfg["entity_types"])
    assert m["micro_precision"] == 1.0
    assert m["micro_recall"] == 1.0
    assert m["micro_f1"] == 1.0


@pytest.mark.parametrize("domain", ["resume", "medical"])
def test_baseline_vs_enhanced(domain):
    cfg = get_domain_config(domain)
    samples = load_resumes(cfg["data_path"], cfg["entity_types"])
    lexicon = load_lexicon(cfg["lexicon_path"])
    base = evaluate_dataset(RuleBasedNER(lexicon, domain=domain).fit(), samples, cfg["entity_types"])
    enh = evaluate_dataset(EnhancedNER(lexicon, domain=domain).fit(), samples, cfg["entity_types"])
    assert enh["micro_f1"] > base["micro_f1"]


def test_extractors():
    rcfg = get_domain_config("resume")
    rs = load_resumes(rcfg["data_path"], rcfg["entity_types"])[0]
    r_out = build_extractor(rcfg["extractor"]).extract(
        rs["text"], EnhancedNER(load_lexicon(rcfg["lexicon_path"]), domain="resume").recognize(rs["text"])
    )
    assert r_out["name"] == "张伟" and r_out["education"][0]["school"] == "浙江大学"

    mcfg = get_domain_config("medical")
    ms = load_resumes(mcfg["data_path"], mcfg["entity_types"])[0]
    m_out = build_extractor(mcfg["extractor"]).extract(
        ms["text"], EnhancedNER(load_lexicon(mcfg["lexicon_path"]), domain="medical").recognize(ms["text"])
    )
    assert m_out["patient_name"] == "王芳"
    assert m_out["department"] == "呼吸内科"
    assert m_out["prescriptions"][0] == {"drug": "阿莫西林胶囊", "dosage": "0.5g"}


def test_literal_newline_paste():
    """从 JSON 复制带字面 \\n 的文本粘贴到交互模式时，应能正常识别。"""
    cfg = get_domain_config("resume")
    samples = load_resumes(cfg["data_path"], cfg["entity_types"])
    raw_text = next(s["text"] for s in samples if s["id"] == "R01")
    pasted = raw_text.replace("\n", "\\n")
    rec = EnhancedNER(load_lexicon(cfg["lexicon_path"]), domain="resume").fit()
    entities = rec.recognize(pasted)
    out = build_extractor(cfg["extractor"]).extract(pasted, entities)
    assert out["location"] == "北京"
    assert out["education"][0]["school"] == "浙江大学"
    assert out["work_experience"][0]["company"] == "字节跳动"
    assert len(out["skills"]) == 5


def test_pretrained_and_hybrid():
    """依赖与本地模型齐备时，验证预训练模型输出格式与融合方案效果。"""
    import importlib.util
    from pathlib import Path

    from src.config import ROOT_DIR

    models_dir = ROOT_DIR / "models"
    if not importlib.util.find_spec("torch") or not importlib.util.find_spec("modelscope"):
        pytest.skip("未安装 torch / modelscope，跳过预训练模型测试")
    if not all((models_dir / d / "pytorch_model.bin").exists() for d in ("resume", "medical")):
        pytest.skip("未下载预训练模型权重，请先执行 python scripts/download_models.py")

    from src.pretrained_ner import HybridNER, PretrainedNER

    for domain in ("resume", "medical"):
        cfg = get_domain_config(domain)
        samples = load_resumes(cfg["data_path"], cfg["entity_types"])
        lexicon = load_lexicon(cfg["lexicon_path"])
        model_ents = PretrainedNER(domain).fit().recognize(samples[0]["text"])
        assert all(
            set(e.keys()) == {"start", "end", "text", "type"}
            and 0 <= e["start"] < e["end"] <= len(samples[0]["text"])
            and e["text"] == samples[0]["text"][e["start"] : e["end"]]
            for e in model_ents
        )
        m = evaluate_dataset(
            HybridNER(domain, lexicon).fit(), samples, entity_types=cfg["entity_types"]
        )
        assert m["micro_f1"] == 1.0
