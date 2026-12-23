# 中文命名实体识别应用设计——简历提取与医疗电子病历抽取

> **对应题目**：方向 2 · 自然语言处理（NLP） / 参考题目 **7**：中文命名实体识别应用设计（如简历信息提取、医疗电子病历实体抽取）
> **覆盖场景**：① 简历信息提取（10 类实体） ② 医疗电子病历实体抽取（9 类实体），同一套框架通过 `--domain` 切换
> **小组**：`[待填写：第 X 组]` ｜ **仓库链接**：`[待填写：https://github.com/xxx/xxx]`

---

## 一、项目简介与功能说明

### 1.1 项目简介

本项目面向中文命名实体识别（Chinese NER）的应用落地，完整覆盖题目 7 给出的两个示例场景：

| 场景 | `--domain` | 实体类别 | 样例数据 |
| --- | --- | --- | --- |
| 简历信息提取 | `resume` | NAME、PHONE、EMAIL、SCHOOL、COMPANY、TITLE、EDU、SKILL、LOCATION、TIME（10 类） | 8 份合成简历 / 124 个实体 |
| 医疗电子病历实体抽取 | `medical` | NAME、AGE、TIME、DEPARTMENT、DISEASE、SYMPTOM、DRUG、DOSAGE、EXAM（9 类） | 5 份合成病历 / 75 个实体 |

两个场景共用同一套识别框架、BIO 标注转换、严格评测与实验脚本，仅在 `config.json` 中切换数据路径、词典与实体类别体系，体现「一套方法、多领域复用」的应用设计思路。

每个场景均实现**四种识别方案**并做效果对比：
- **规则词典基线**（`RuleBasedNER`）：正则 + 词典首次匹配；
- **上下文增强方案**（`EnhancedNER`，本组改进）：领域触发词 + 词典最长匹配 + 优先级重叠消解，解决短实体嵌套在长实体内部的误判（如「南京」落入「南京大学」、「胃炎」落入「慢性胃炎」），并能从「主诉 / 诊断 / 技能」等上下文抽取词典外新实体；
- **领域预训练模型**（`PretrainedNER`）：直接加载 ModelScope 上已训练好的中文领域 NER 模型权重，无需本组训练——简历用 char-BiLSTM-CRF（公开 Resume 集 F1=94.18%），病历用 StructBERT-CRF（CMeEE 集 F1=68.97%）；
- **模型 + 规则融合**（`HybridNER`，本组最终方案）：以规则高置信结构化字段与预训练模型语义实体互补，长度优先消解重叠，兼顾格式稳定性与语义泛化能力。

同时提供 `to_bio()` / `bio_to_entities()` 标注转换接口，支持后续在自有标注集上微调 BERT-BiLSTM-CRF。

### 1.2 核心功能

| 功能 | 说明 | 对应模块 |
| --- | --- | --- |
| 双领域配置切换 | `config.json` 管理两个场景的数据、词典、实体类别 | `src/config.py` |
| 数据加载与校验 | 读取字符级标注数据，校验实体跨度与类型合法性 | `src/data_loader.py` |
| BIO 标注转换 | 实体跨度 ↔ BIO 序列，对接预训练模型训练/解码 | `src/data_loader.py` |
| 实体识别 | 规则基线、上下文增强（按领域分派触发词） | `src/ner.py` |
| 预训练模型与融合 | 加载现成领域 NER 权重、标签映射、偏移校正、模型+规则融合 | `src/pretrained_ner.py` |
| 模型下载 | 从 ModelScope 拉取双领域模型并自动应用词表兼容补丁 | `scripts/download_models.py` |
| 结构化抽取 | 简历 JSON / 病历 JSON（患者、症状、诊断、检查、处方） | `src/extractor.py` |
| 严格评测 | 实体级 Precision / Recall / Micro-F1 / Macro-F1 | `src/evaluator.py` |
| 命令行应用 | 示例演示、按编号识别、自定义文本识别、方案切换、交互模式 | `main.py` |

### 1.3 本组工作与贡献说明

- 设计并标注两个领域的合成数据集：8 份简历（124 实体）+ 5 份电子病历（75 实体），全部为虚构信息，无隐私风险；
- 构建简历 10 类词典与病历 6 类词典，设计实体级严格匹配评测器；
- 针对不同领域分别设计上下文触发词规则与重叠消解策略，使增强方案在两个领域均优于基线；
- **集成现成领域预训练模型**（非直接搬运）：完成 Resume 8 类 / CMeEE 9 类标签到本项目 10 类 / 9 类体系的映射，修正简历 BiLSTM 模型 `[CLS]` 占位导致的 +1 字符偏移，并在 `scripts/download_models.py` 中补齐 3 行特殊 token 词表以兼容新版 ModelScope；
- **提出 HybridNER 融合策略**：规则高置信字段 > 模型与词典长度竞争 > 重叠消解，实验表明纯模型直接套用自定义格式会明显掉点，融合方案在合成评测集与独立泛化样本上均取得最优；
- 实现双领域结构化输出（简历 JSON / 病历 JSON）与 BIO 转换接口，形成完整「识别 → 抽取 → 评测」应用闭环。

---

## 二、环境依赖与安装步骤

### 2.1 环境要求

- Python **3.9 及以上**（已在 Python 3.13 验证）
- **轻量版**（仅规则方案 `baseline` / `enhanced`）：零第三方依赖，无需 GPU、无需联网
- **完整版**（含预训练模型与融合方案）：需安装 `torch / transformers / modelscope` 等依赖，并联网下载约 430 MB 模型权重；CPU 即可推理，无需 GPU

### 2.2 安装

```bash
git clone https://github.com/你的用户名/你的仓库名.git
cd 你的仓库名

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 完整版（复现全部四种方案的实验结果）
pip install -r requirements.txt
python scripts/download_models.py

# 若只想跑零依赖规则方案，可跳过上面两条，直接：
# pip install -r requirements-lite.txt
# python main.py --demo

# 可选：安装测试工具
pip install pytest
```

> 模型权重保存在 `models/`，已被 `.gitignore` 忽略，不随代码提交；首次复现时执行 `python scripts/download_models.py` 即可自动拉取。若仅运行规则方案而未安装模型依赖，`experiments/run_experiment.py` 会自动跳过模型对比并给出提示。

### 2.3 配置文件说明

| 文件 | 作用 |
| --- | --- |
| `config.json` | `active_domain` 默认领域、`domains` 双领域配置（数据路径、词典、实体类别）、`pretrained` 现成模型 ID |
| `src/config.py` | 读取 `config.json`，`get_domain_config(domain)` 返回指定领域绝对路径配置 |
| `requirements.txt` | 完整版依赖清单（作业必交，可复现全部四种方案） |
| `requirements-lite.txt` | 零依赖规则方案说明清单 |
| `pyproject.toml` | 项目元数据、可选依赖组（`dev` / `model`）、pytest 配置 |
| `.env.example` | 模型仓库 Token 样例（`.env` 已被 `.gitignore` 忽略） |
| `.gitignore` / `.editorconfig` / `.gitattributes` / `LICENSE` | 版本控制、编码规范与开源许可 |

如需切换默认领域，把 `config.json` 中 `active_domain` 改为 `"medical"` 即可。

---

## 三、运行教程与使用说明

所有命令均在**项目根目录**执行。

### 3.1 运行示例（推荐先跑这两条）

```bash
# 场景一：简历信息提取
python main.py --domain resume --demo

# 场景二：医疗电子病历实体抽取
python main.py --domain medical --demo
```

每条命令均输出：四种方案评测指标、首条样本原文、识别出的实体及偏移、结构化输出 JSON。

### 3.2 其他用法

```bash
# 指定识别方案：baseline / enhanced（默认）/ pretrained / hybrid / all
python main.py --method pretrained --demo
python main.py --domain medical --method hybrid --demo
python main.py --method all --eval                 # 四种方案完整对比

# 仅运行当前领域评测
python main.py --domain resume --eval
python main.py --domain medical --eval

# 按编号识别指定样本
python main.py --domain resume --id R01
python main.py --domain medical --method hybrid --id M01

# 自定义文本识别（自动识别简历 / 病历领域）
python main.py --text "姓名：张伟，就读于浙江大学，本科，熟悉 Python"
python main.py --text "患者姓名：吴磊｜科室：皮肤科｜主诉：皮疹、瘙痒。诊断：急性荨麻疹。"

# 运行独立测试样本（简历 + 病历，含词典外新词）
python main.py --samples
python main.py --domain medical --method hybrid --samples

# 交互模式（未指定 --domain 时按每次输入自动切换领域）
python main.py

# 一键复现两个领域的完整实验并导出结果表
python experiments/run_experiment.py
```

### 3.3 运行测试

```bash
pip install pytest
pytest
```

> 未安装模型依赖或未下载权重时，预训练相关测试会自动跳过（`pytest.skip`），其余测试全部通过。

### 3.4 常见问题

| 问题 | 解决方法 |
| --- | --- |
| 提示 `找不到配置文件` / `找不到数据文件` | 确认在项目根目录运行，且 `config.json`、`data/raw/` 文件齐全 |
| `ModuleNotFoundError: No module named 'src'` | 确认直接运行 `main.py` 或 `experiments/run_experiment.py`，两者已自动加入 `sys.path` |
| Windows 控制台中文乱码 | `Settings → Editor → File Encodings` 全设 UTF-8，或设置 `PYTHONIOENCODING=utf-8` |
| 病历文本识别出的实体很少 / 结构化字段为空 | 未指定 `--domain` 时程序会按关键词自动识别领域（患者/主诉/诊断等 → medical）；若显式传了 `--domain resume` 则不会自动切换，请去掉该参数或改为 `--domain medical` |
| 交互模式粘贴整段简历后 `location` 吞掉整段文本 | 从 JSON 复制时会带字面 `\n`；现已自动还原为真实换行。若粘贴的是多行原文，建议改用 `python main.py --id R01` 或 `--samples` 直接运行完整样本 |
| 运行 `--method pretrained` 提示未找到模型 | 先执行 `python scripts/download_models.py`；若提示缺依赖，执行 `pip install -r requirements.txt` |
| 简历模型报 `index out of range in self` | `scripts/download_models.py` 已包含词表兼容补丁；若手动复制模型文件，请重新执行该脚本完成补丁 |

---

## 四、项目目录结构说明

```text
ner-resume-project/
├── README.md                       # 项目说明文档（本文件，作业必交）
├── config.json                     # 双领域配置 + 实体类别 + 预训练模型 ID
├── requirements.txt                # 完整版依赖清单（作业必交）
├── requirements-lite.txt           # 零依赖规则方案说明
├── pyproject.toml                  # 项目元数据、可选依赖与 pytest 配置
├── LICENSE                         # MIT 许可证
├── .gitignore / .env.example / .editorconfig / .gitattributes
├── main.py                         # 主入口：--domain / --method 切换领域与方案
├── scripts/
│   └── download_models.py          # 下载 ModelScope 双领域模型 + 词表兼容补丁
├── models/                         # 本地模型权重（.gitignore 忽略，按脚本下载）
├── src/
│   ├── __init__.py                 # 模块说明
│   ├── config.py                   # 配置加载与领域配置解析
│   ├── data_loader.py              # 标注数据加载、校验、BIO 转换
│   ├── ner.py                      # 规则基线、领域上下文增强
│   ├── pretrained_ner.py           # 预训练模型接入、标签映射、HybridNER 融合
│   ├── extractor.py                # ResumeExtractor / MedicalRecordExtractor
│   └── evaluator.py                # 实体级严格匹配评测与结果导出
├── data/
│   ├── raw/
│   │   ├── resumes.json            # 简历：8 份 / 124 实体
│   │   ├── lexicon.json            # 简历实体词典
│   │   ├── medical_records.json    # 电子病历：5 份 / 75 实体
│   │   ├── medical_lexicon.json    # 病历实体词典
│   │   └── test_samples.json       # 12 条独立测试样本（含词典外新词与边界情况）
│   └── processed/                  # 预处理中间产物（预留）
├── experiments/
│   ├── run_experiment.py           # 双领域一键复现实验脚本
│   └── results/                    # 实验结果样例（JSON + Markdown）
├── tests/
│   └── test_pipeline.py            # 自动化测试（覆盖两个领域）
└── outputs/                        # 结构化结果输出目录（预留）
```

---

## 五、实验结果样例展示

在 Python 3.13、实体级严格匹配（类型 + 起止位置完全一致）下运行 `python experiments/run_experiment.py`：

### 场景一：简历信息提取（8 份简历 / 124 个实体）

| 方法 | Precision | Recall | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 规则词典基线 | 0.9538 | 1.0000 | 0.9764 | 0.9801 |
| 上下文增强（本组规则方案） | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 领域预训练模型（现成权重） | 0.7317 | 0.2419 | 0.3636 | 0.3243 |
| 模型 + 规则融合（本组最终方案） | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### 场景二：医疗电子病历实体抽取（5 份病历 / 75 个实体）

| 方法 | Precision | Recall | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 规则词典基线 | 0.9615 | 1.0000 | 0.9804 | 0.9804 |
| 上下文增强（本组规则方案） | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 领域预训练模型（现成权重） | 0.8837 | 0.5067 | 0.6441 | 0.4401 |
| 模型 + 规则融合（本组最终方案） | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

> **为什么纯预训练模型分数偏低？** 公开 Resume / CMeEE 模型是在自然叙述句上训练的，标签体系也与本项目不同（缺少电话、邮箱、技能、时间、剂量等格式类），直接套用「｜」分隔的结构化简历/病历时会出现字段跨界与类别缺失，因此 Recall 偏低；这正说明领域适配与「模型 + 规则」融合的必要性，而非预训练模型本身效果差（官方 Resume F1=94.18%、CMeEE F1=68.97%）。

### 结构化输出样例

简历（R01）：

```json
{
  "name": "张伟", "phone": "13812345678", "email": "zhangwei@example.com", "location": "北京",
  "education": [{"school": "浙江大学", "degree": "本科", "time": "2018年9月至2022年6月"}],
  "work_experience": [{"company": "字节跳动", "title": "算法工程师", "time": "2022年7月至2024年3月"}],
  "skills": ["Python", "PyTorch", "机器学习", "SQL", "Linux"]
}
```

电子病历（M01）：

```json
{
  "patient_name": "王芳", "age": "34岁", "visit_time": "2024年3月15日", "department": "呼吸内科",
  "symptoms": ["咳嗽", "发热", "咽痛", "胸闷"],
  "diagnoses": ["急性支气管炎"],
  "examinations": ["血常规", "胸部X线"],
  "prescriptions": [
    {"drug": "阿莫西林胶囊", "dosage": "0.5g"},
    {"drug": "布洛芬缓释胶囊", "dosage": "0.3g"}
  ]
}
```

> 说明：当前为小规模合成数据集，用于验证双领域方法的有效性与可复现性。扩展到真实数据时需重新运行脚本并更新报告数值。

### 独立样本测试（`python main.py --samples`）

额外提供 12 条不参与标注集与词典构建的测试样本（S1/S2/S5–S8 简历、S3/S4/S9–S12 病历），覆盖词典内实体、词典外新词、嵌套歧义与多段经历等情况，用于验证泛化能力（数值为「关键实体命中数」）：

| 样本 | 场景与难点 | 规则词典基线 | 上下文增强 | 领域预训练模型 | 模型 + 规则融合 |
| --- | --- | ---: | ---: | ---: | ---: |
| S1 | 简历：词典外学校/公司/技能（东南大学 / 小红书 / Go 等） | 2/9 | 9/9 | 5/9 | 9/9 |
| S2 | 简历：词典外公司/技能（大疆创新 / RTOS 等） | 2/8 | 8/8 | 4/8 | 8/8 |
| S3 | 病历：词典外科室/症状/诊断（皮肤科 / 急性荨麻疹） | 3/8 | 8/8 | 5/8 | 8/8 |
| S4 | 病历：多诊断与词典外症状（干眼症 / 视疲劳） | 3/9 | 9/9 | 6/9 | 9/9 |
| S5 | 简历：全词典内实体（回归验证，清华 / 字节跳动等） | 10/10 | 10/10 | 4/10 | 10/10 |
| S6 | 简历：嵌套歧义（意向城市「武汉」⊂「华中科技大学」） | 8/9 | 9/9 | 6/9 | 9/9 |
| S7 | 简历：英文技能含符号（C++ / Vue.js / Webpack） | 7/10 | 10/10 | 3/10 | 10/10 |
| S8 | 简历：大专学历与两段工作经历（美团 + 小米科技） | 8/10 | 10/10 | 6/10 | 10/10 |
| S9 | 病历：呼吸内科标准病例（含检查/处方词典内实体） | 10/11 | 11/11 | 7/11 | 11/11 |
| S10 | 病历：心血管慢病长诊断名（14 个关键实体） | 14/14 | 14/14 | 8/14 | 14/14 |
| S11 | 病历：消化内科含词典外症状（反酸 / 恶心） | 12/12 | 12/12 | 7/12 | 12/12 |
| S12 | 病历：内分泌科含词典外症状（多饮 / 多尿 / 体重下降） | 9/10 | 10/10 | 6/10 | 10/10 |

---

## 六、预训练模型方案与后续微调方向

### 6.1 已接入的现成领域模型（`--method pretrained`）

| 领域 | 模型 ID（ModelScope） | 结构 | 官方训练数据 | 官方 F1 |
| --- | --- | --- | --- | ---: |
| 简历 | `iic/nlp_lstm_named-entity-recognition_chinese-resume` | char-BiLSTM-CRF | Resume（4,761 句） | 94.18% |
| 病历 | `iic/nlp_raner_named-entity-recognition_chinese-base-cmeee` | StructBERT-CRF | CMeEE（3,000 句） | 68.97% |

`src/pretrained_ner.py` 完成三件事：
1. 将模型原始标签（ resume 的 `NAME/ORG/TITLE/EDU/LOC`、病历的 `dep/dis/sym/dru/ite`）映射为本项目的 10 类 / 9 类；其中简历 `ORG` 按所在行上下文细分为 `SCHOOL` / `COMPANY`；
2. 修正简历 BiLSTM 模型 `[CLS]` 占位导致的 +1 字符偏移，并清洗跨行、跨字段与首尾标点误判；
3. `HybridNER` 按「规则高置信字段（优先级 3）> 模型与词典长度竞争（优先级 2）」融合，既保留结构化字段抽取的稳定性，又用模型补出词典外语义实体。

### 6.2 后续可拓展：基于本组标注集微调

1. 使用 `src/data_loader.py` 的 `to_bio()` 将两领域标注转为 BIO 标签；
2. 以 `bert-base-chinese` / `iic/nlp_raner_named-entity-recognition_chinese-base-cmeee` 为底座，在 BIO 数据上微调并替换 `PretrainedNER`；
3. 扩充真实公开数据（Resume、CMeEE）后重新运行 `experiments/run_experiment.py` 更新对比表格。

---

## 七、作业提交要求对照检查表

| 作业要求 | 本仓库落实情况 |
| --- | --- |
| 托管至 GitHub / Gitee / GitLab 且公开可访问 | `[建仓后填写仓库链接并确认公开]` |
| 根目录包含完整 `README.md` | ✅ 覆盖简介、依赖、运行、结构、双领域结果样例 |
| 提供 `requirements.txt` | ✅ 已提供 |
| 代码结构清晰、关键模块有功能注释 | ✅ 每个模块含 docstring 与关键逻辑注释 |
| 可按 README 步骤运行并复现实验结果 | ✅ `main.py --demo` 与 `experiments/run_experiment.py` 双领域四方案均实测验证 |
| 禁止直接搬运未修改的开源项目 | ✅ 预训练权重为公开模型，本组完成了标签映射、偏移校正、词表兼容补丁与 HybridNER 融合，见「1.3 / 6.1」 |
| 报告中体现仓库链接 | `[提交报告时粘贴本仓库链接]` |

---

## 八、小组成员与分工

| 姓名 | 学号 | 负责模块 | 贡献说明 |
| --- | --- | --- | --- |
| `[待填写]` | `[待填写]` | 数据构建与标注 | 简历/病历数据集、实体体系与词典 |
| `[待填写]` | `[待填写]` | 识别模型设计 | 基线与双领域上下文增强规则 |
| `[待填写]` | `[待填写]` | 预训练模型集成 | 模型选型、标签映射、偏移校正与 HybridNER 融合 |
| `[待填写]` | `[待填写]` | 实验与报告 | 评测脚本、结构化抽取与文档 |
