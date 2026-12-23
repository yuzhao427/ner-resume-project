"""实验复现脚本：在简历与医疗电子病历两个领域对比四种方案。

运行（项目根目录）：
    python experiments/run_experiment.py

输出：
    experiments/results/eval_{domain}_{method}.json
    experiments/results/results_summary.md

四种方案：
    baseline   ：规则词典基线
    enhanced   ：上下文增强（本组规则方案，零第三方依赖）
    pretrained ：现成领域预训练模型（ModelScope 权重，无需训练）
    hybrid     ：预训练模型 + 规则融合（本组最终方案）
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DOMAINS, RESULTS_DIR, ROOT_DIR, get_domain_config
from src.data_loader import load_json, load_lexicon, load_resumes
from src.evaluator import evaluate_dataset, save_results
import main as cli
from main import METHOD_LABELS, build_recognizer


def try_pretrained() -> bool:
    """检测预训练模型依赖与本地权重是否齐备。"""
    try:
        import torch  # noqa: F401
        from modelscope.pipelines import pipeline  # noqa: F401

        return (ROOT_DIR / "models" / "resume" / "pytorch_model.bin").exists() and (
            ROOT_DIR / "models" / "medical" / "pytorch_model.bin"
        ).exists()
    except ImportError:
        return False


def main() -> None:
    use_pretrained = try_pretrained()
    if not use_pretrained:
        print("[提示] 未检测到预训练模型依赖或本地权重，本次仅运行两种规则方案。")
        print("       执行 pip install -r requirements.txt 与 python scripts/download_models.py 可启用模型对比。")

    method_order = ["baseline", "enhanced", "pretrained", "hybrid"] if use_pretrained else ["baseline", "enhanced"]
    sample_items = load_json(ROOT_DIR / "data" / "raw" / "test_samples.json")

    lines = [
        "# 任务7 实验结果汇总（可复现）",
        "",
        "- 评测方式：实体级严格匹配（实体类型 + 起止位置完全一致）",
        "- 覆盖场景：简历信息提取、医疗电子病历实体抽取",
        "- 预训练模型：简历 `iic/nlp_lstm_named-entity-recognition_chinese-resume`（Resume F1=94.18%）、"
        "病历 `iic/nlp_raner_named-entity-recognition_chinese-base-cmeee`（CMeEE F1=68.97%）",
        "",
    ]

    for domain in DOMAINS:
        cfg = get_domain_config(domain)
        samples = load_resumes(cfg["data_path"], cfg["entity_types"])
        lexicon = load_lexicon(cfg["lexicon_path"])
        summary = {}

        lines += [
            f"## 场景：{cfg['label']}（`--domain {domain}`）",
            "",
            f"- 样本数：{len(samples)}，实体类别数：{len(cfg['entity_types'])}，"
            f"真实实体总数：{sum(len(s['entities']) for s in samples)}",
            "",
            "| 方法 | Precision | Recall | Micro-F1 | Macro-F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]

        for key in method_order:
            rec = build_recognizer(domain, key, lexicon)
            m = evaluate_dataset(rec, samples, entity_types=cfg["entity_types"])
            summary[key] = m
            save_results(m, f"eval_{domain}_{key}.json")
            lines.append(
                f"| {METHOD_LABELS[key]} | {m['micro_precision']:.4f} | {m['micro_recall']:.4f} "
                f"| {m['micro_f1']:.4f} | {m['macro_f1']:.4f} |"
            )
            print(
                f"[{domain}] {METHOD_LABELS[key]}: P={m['micro_precision']:.4f}, R={m['micro_recall']:.4f}, "
                f"Micro-F1={m['micro_f1']:.4f}, Macro-F1={m['macro_f1']:.4f}"
            )

        lines += ["", "### 上下文增强方案各类别 F1", "", "| 实体类型 | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: |"]
        for etype in cfg["entity_types"]:
            s = summary["enhanced"]["per_type"][etype]
            lines.append(f"| {etype} | {s['precision']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} |")
        lines.append("")

    # 独立泛化样本（含词典外新词）结果
    lines += [
        "## 独立测试样本（含词典外新词，不参与标注集与词典构建）",
        "",
        "| 样本 | 领域 | " + " | ".join(METHOD_LABELS[m] for m in method_order) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in method_order) + " |",
    ]
    recognizers = {}
    for item in sample_items:
        dom = item["domain"]
        if dom not in recognizers:
            lex = load_lexicon(get_domain_config(dom)["lexicon_path"])
            recognizers[dom] = {m: build_recognizer(dom, m, lex) for m in method_order}
        row = []
        for m in method_order:
            ents = recognizers[dom][m].recognize(item["text"])
            found = {e["text"] for e in ents}
            hits = sum(1 for h in item["expected_highlights"] if h in found)
            row.append(f"{hits}/{len(item['expected_highlights'])}")
        lines.append(f"| {item['id']} | {dom} | " + " | ".join(row) + " |")
        print(f"[样本 {item['id']} / {dom}] 关键实体命中：" + ", ".join(
            f"{METHOD_LABELS[m]}={r}" for m, r in zip(method_order, row)
        ))
    lines.append("")

    out = RESULTS_DIR / "results_summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"结果已导出：{out}")


if __name__ == "__main__":
    main()
