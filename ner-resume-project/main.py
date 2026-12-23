"""任务7 主入口：中文命名实体识别应用（简历信息提取 + 医疗电子病历实体抽取）。

用法（在项目根目录执行）：
    python main.py --demo                       # 运行当前领域的示例与效果对比
    python main.py --domain medical --demo      # 切换到医疗电子病历领域
    python main.py --method pretrained --demo   # 使用现成预训练模型识别
    python main.py --method hybrid --demo       # 使用「模型 + 规则」融合方案
    python main.py --method all --eval          # 四种方案完整评测对比
    python main.py --domain medical --id M01    # 识别指定病历并输出结构化 JSON
    python main.py --text "姓名：张伟，就读于浙江大学，本科"  # 自定义文本识别
    python main.py --samples                    # 运行独立测试样本（简历 + 病历）
    python main.py                              # 交互模式

说明：--method enhanced（默认）仅依赖 Python 标准库，开箱即用；
      --method pretrained / hybrid 需先执行 python scripts/download_models.py。
      未指定 --domain 时，程序会根据输入文本的关键词自动识别简历 / 病历领域。
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import ACTIVE_DOMAIN, DOMAINS, MODEL_CFG, ROOT_DIR, get_domain_config
from src.data_loader import load_json, load_lexicon, load_resumes
from src.evaluator import evaluate_dataset
from src.extractor import build_extractor
from src.ner import EnhancedNER, RuleBasedNER

METHOD_LABELS = {
    "baseline": "规则词典基线",
    "enhanced": "上下文增强（本组规则方案）",
    "pretrained": "领域预训练模型（现成权重）",
    "hybrid": "模型 + 规则融合（本组最终方案）",
}
ALL_METHODS = list(METHOD_LABELS)

# 领域自动识别的关键词（出现越多越倾向该领域）
MEDICAL_HINTS = ("患者", "主诉", "诊断", "处方", "科室", "就诊", "查体")
RESUME_HINTS = ("意向城市", "教育经历", "工作经历", "技能", "邮箱", "求职")

_PIPELINE_CACHE: dict = {}


def detect_domain(text: str) -> str:
    """根据关键词自动判断输入文本属于简历还是病历领域。

    解决的问题：默认领域是 resume，直接粘贴病历文本会走简历规则，
    导致科室 / 症状 / 诊断等实体丢失。自动识别后无需手动 --domain medical。
    """
    medical_score = sum(text.count(k) for k in MEDICAL_HINTS)
    resume_score = sum(text.count(k) for k in RESUME_HINTS)
    return "medical" if medical_score > resume_score else "resume"


def pipeline_for(domain: str, method: str):
    """带缓存的流水线构造，交互模式切换领域时避免重复初始化。"""
    if (domain, method) not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[(domain, method)] = build_pipeline(domain, method)
    return _PIPELINE_CACHE[(domain, method)]


def build_recognizer(domain: str, method: str, lexicon):
    """按领域与方案构造识别器；预训练相关模块按需导入以保持默认零依赖。"""
    if method == "baseline":
        return RuleBasedNER(lexicon, domain=domain).fit()
    if method == "enhanced":
        return EnhancedNER(lexicon, domain=domain).fit()
    if method in {"pretrained", "hybrid"}:
        from src.pretrained_ner import HybridNER, PretrainedNER

        if method == "pretrained":
            return PretrainedNER(domain=domain).fit()
        return HybridNER(domain=domain, lexicon=lexicon).fit()
    raise ValueError(f"未知方案：{method}")


def build_pipeline(domain: str, method: str = "enhanced"):
    """按领域加载数据、词典并构造识别器与结构化抽取器。"""
    cfg = get_domain_config(domain)
    samples = load_resumes(cfg["data_path"], cfg["entity_types"])
    lexicon = load_lexicon(cfg["lexicon_path"])
    recognizer = build_recognizer(domain, method, lexicon)
    extractor = build_extractor(cfg["extractor"])
    return cfg, samples, lexicon, recognizer, extractor


def show_entities(entities) -> None:
    print("\n[识别出的实体]")
    if not entities:
        print("  （无）")
    for e in entities:
        print(f"  {e['type']:<12} {e['text']:<28} [{e['start']}, {e['end']})")


def run_samples(domain_filter: str = None, method: str = "enhanced") -> None:
    """运行独立测试样本，展示识别结果与关键实体命中情况。"""
    path = ROOT_DIR / "data" / "raw" / "test_samples.json"
    items = load_json(path)
    if domain_filter:
        items = [s for s in items if s["domain"] == domain_filter]
    pipelines = {}
    print(f"独立测试样本：{len(items)} 条（不参与标注集与词典构建，含词典外新词）｜方案：{METHOD_LABELS[method]}")

    for item in items:
        dom = item["domain"]
        if dom not in pipelines:
            pipelines[dom] = build_pipeline(dom, method)
        cfg, _, _, recognizer, extractor = pipelines[dom]
        text = item["text"]
        ents = recognizer.recognize(text)
        found = {e["text"] for e in ents}
        hits = [h for h in item["expected_highlights"] if h in found]
        misses = [h for h in item["expected_highlights"] if h not in found]

        print(f"\n=== {item['id']} · {item['title']}（{cfg['label']}）===")
        print(text)
        show_entities(ents)
        print(f"[实体数] {len(ents)}  [关键实体命中] {len(hits)}/{len(item['expected_highlights'])}")
        if misses:
            print(f"[未命中] {misses}")
        print("[结构化输出 JSON]")
        print(json.dumps(extractor.extract(text, ents), ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="中文命名实体识别应用设计（双领域）")
    parser.add_argument("--domain", choices=list(DOMAINS.keys()), default=None, help="应用领域")
    parser.add_argument(
        "--method",
        choices=ALL_METHODS + ["all"],
        default="enhanced",
        help="识别方案：baseline / enhanced（默认，零依赖）/ pretrained / hybrid / all",
    )
    parser.add_argument("--demo", action="store_true", help="示例识别 + 结构化输出 + 效果对比")
    parser.add_argument("--id", type=str, help="按样本编号识别（如 R01 / M01）")
    parser.add_argument("--text", type=str, help="对自定义文本做实体识别")
    parser.add_argument("--eval", action="store_true", help="仅运行当前领域评测")
    parser.add_argument("--samples", action="store_true", help="运行独立测试样本（默认覆盖两个领域）")
    args = parser.parse_args()

    domain = args.domain or ACTIVE_DOMAIN
    method = args.method

    if args.samples:
        if method == "all":
            for m in ALL_METHODS:
                run_samples(args.domain, m)
        else:
            run_samples(args.domain, method)
        return

    cfg, samples, lexicon, _, extractor = build_pipeline(domain, "enhanced")

    if args.text:
        dom = args.domain or detect_domain(args.text)
        cfg2, _, lex2, rec2, ext2 = pipeline_for(dom, method if method != "all" else "hybrid")
        print(f"领域：{cfg2['label']}（{cfg2['name']}）｜实体类别 {len(cfg2['entity_types'])} 类")
        if not args.domain:
            print("[提示] 已根据文本自动识别领域；如需固定领域可加 --domain resume / medical")
        show_entities(rec2.recognize(args.text))
        print("\n[结构化输出 JSON]")
        print(json.dumps(ext2.extract(args.text, rec2.recognize(args.text)), ensure_ascii=False, indent=2))
        return

    if args.id:
        dom = args.domain
        target = None
        if dom is None:
            for d in DOMAINS:
                cand = next(
                    (s for s in pipeline_for(d, "enhanced")[1] if s["id"] == args.id),
                    None,
                )
                if cand is not None:
                    dom, target = d, cand
                    break
        else:
            target = next((s for s in samples if s["id"] == args.id), None)
        if target is None:
            all_ids = [s["id"] for d in DOMAINS for s in pipeline_for(d, "enhanced")[1]]
            print(f"未找到编号 {args.id}，可选：{all_ids}")
            return
        cfg2, _, lex2, rec2, ext2 = pipeline_for(dom, method if method != "all" else "hybrid")
        print(f"领域：{cfg2['label']}（{cfg2['name']}）｜实体类别 {len(cfg2['entity_types'])} 类")
        if not args.domain:
            print("[提示] 已根据编号自动识别领域；如需固定领域可加 --domain resume / medical")
        entities = rec2.recognize(target["text"])
        show_entities(entities)
        print("\n[结构化输出 JSON]")
        print(json.dumps(ext2.extract(target["text"], entities), ensure_ascii=False, indent=2))
        return

    if args.eval or args.demo:
        print(f"领域：{cfg['label']}（{cfg['name']}）｜样本 {len(samples)} 条｜实体类别 {len(cfg['entity_types'])} 类")
        print(f"预训练模型配置：{MODEL_CFG['pretrained_model']}（现成领域模型见 config.json / pretrained）")
        methods = ALL_METHODS if method == "all" else [method]
        for m in methods:
            rec = build_recognizer(domain, m, lexicon)
            metrics = evaluate_dataset(rec, samples, entity_types=cfg["entity_types"])
            print(
                f"{METHOD_LABELS[m]}: Precision={metrics['micro_precision']:.4f}, "
                f"Recall={metrics['micro_recall']:.4f}, Micro-F1={metrics['micro_f1']:.4f}, "
                f"Macro-F1={metrics['macro_f1']:.4f}"
            )
        if args.eval:
            return

        sample = samples[0]
        recognizer = build_recognizer(domain, method if method != "all" else "hybrid", lexicon)
        print(f"\n=== 示例：{sample['id']}（方案：{METHOD_LABELS[method if method != 'all' else 'hybrid']}） ===")
        print(sample["text"])
        entities = recognizer.recognize(sample["text"])
        show_entities(entities)
        print("\n[结构化输出 JSON]")
        print(json.dumps(extractor.extract(sample["text"], entities), ensure_ascii=False, indent=2))
        return

    print(
        f"输入任意文本进行实体识别（当前方案：{METHOD_LABELS[method if method != 'all' else 'hybrid']}），"
        "输入 exit / quit 退出。未指定 --domain 时会按文本自动识别简历 / 病历领域。"
    )
    current_domain = domain if args.domain else None
    while True:
        try:
            text = input("\n请输入文本 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if args.domain:
            dom = args.domain
        else:
            dom = detect_domain(text)
            if dom != current_domain:
                cfg2 = pipeline_for(dom, method if method != "all" else "hybrid")[0]
                print(f"[自动识别领域] {cfg2['label']}（{cfg2['name']}）")
            current_domain = dom
        cfg2, _, _, rec2, ext2 = pipeline_for(dom, method if method != "all" else "hybrid")
        entities = rec2.recognize(text)
        show_entities(entities)
        print("\n[结构化输出 JSON]")
        print(json.dumps(ext2.extract(text, entities), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
