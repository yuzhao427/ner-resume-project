"""从 ModelScope 下载双领域预训练 NER 模型到本地 models/ 目录。

用法：
    python scripts/download_models.py              # 下载两个领域模型
    python scripts/download_models.py --domain resume
    python scripts/download_models.py --domain medical

模型文件体积较大，默认被 .gitignore 忽略，不随代码仓库提交；
评审/复现时执行本脚本即可自动拉取。
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

MODEL_IDS = {
    "resume": "iic/nlp_lstm_named-entity-recognition_chinese-resume",
    "medical": "iic/nlp_raner_named-entity-recognition_chinese-base-cmeee",
}

FILE_LIST_API = "https://modelscope.cn/api/v1/models/{model_id}/repo/files?Revision=master"
FILE_DOWNLOAD_API = (
    "https://modelscope.cn/api/v1/models/{model_id}/repo?Revision=master&FilePath={path}"
)


def download_domain(domain: str) -> Path:
    """下载单个领域的全部模型文件，已存在且大小一致则跳过。"""
    model_id = MODEL_IDS[domain]
    target = MODELS_DIR / domain
    target.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(FILE_LIST_API.format(model_id=model_id))
    with urllib.request.urlopen(req, timeout=30) as resp:
        files = json.load(resp)["Data"]["Files"]
    for item in files:
        if item["Type"] != "blob":
            continue
        path = item["Path"]
        size = int(item.get("Size", 0))
        dest = target / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size == size and size > 0:
            print(f"  [跳过] {domain}/{path} ({size / 1e6:.1f} MB)")
            continue
        url = FILE_DOWNLOAD_API.format(model_id=model_id, path=path)
        print(f"  [下载] {domain}/{path} ({size / 1e6:.1f} MB) ...", flush=True)
        with urllib.request.urlopen(url, timeout=180) as resp, open(dest, "wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
    print(f"[完成] {domain} -> {target}")
    return target


def patch_resume_vocab(model_dir: Path) -> None:
    """兼容补丁：ModelScope 新版 NLPTokenizerForLSTM 会生成 [CLS]/[SEP]/[MASK]
    三个特殊 token（索引 17892~17894），而官方权重 embedding 仅 17892 行。
    这里为 embedding 补齐 3 行零向量并同步 vocab_size，不改动任何原有权重。
    """
    import json
    import torch

    weights = model_dir / "pytorch_model.bin"
    cfg = model_dir / "config.json"
    if not weights.exists() or not cfg.exists():
        return
    state = torch.load(weights, map_location="cpu", weights_only=True)
    key = "embedding.embedding.weight"
    if key not in state:
        return
    w = state[key]
    target = 17895
    if w.shape[0] < target:
        pad = torch.zeros(target - w.shape[0], w.shape[1], dtype=w.dtype)
        state[key] = torch.cat([w, pad], dim=0)
        torch.save(state, weights)
        conf = json.loads(cfg.read_text(encoding="utf-8"))
        conf["vocab_size"] = target
        cfg.write_text(json.dumps(conf, ensure_ascii=False, indent=2), encoding="utf-8")
        print("  [兼容补丁] 简历模型 embedding 补齐至 17895 行（特殊 token 占位）")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载双领域预训练 NER 模型")
    parser.add_argument("--domain", choices=list(MODEL_IDS), help="仅下载指定领域")
    args = parser.parse_args()
    domains = [args.domain] if args.domain else list(MODEL_IDS)
    for domain in domains:
        target = download_domain(domain)
        if domain == "resume":
            patch_resume_vocab(target)


if __name__ == "__main__":
    main()
