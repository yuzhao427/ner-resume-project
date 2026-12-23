#Chinese-Resume-Medical-Ner
课程项目 · 任务 7：中文命名实体识别应用设计（简历信息提取 + 医疗电子病历实体抽取）
一套 NER 框架支持两个领域，通过 --domain 或自动识别切换；规则基线、上下文增强规则方案、领域预训练模型、模型+规则融合四种方案完整对比，实验一键复现。
公开仓库链接：[https://github.com/yuzhao427/ner-resume-project]　组号：[11]
一、项目简介
1.1 项目做什么
中文命名实体识别（NER）应用设计，覆盖任务 7 括号中的两个示例场景：
场景
--domain
实体类别（9–10 类）
标注数据
结构化输出
简历信息提取
resume
姓名 / 电话 / 邮箱 / 学校 / 公司 / 职位 / 学历 / 技能 / 城市 / 时间
8 份 / 124 实体
基本信息、教育经历、工作经历、技能清单
医疗电子病历实体抽取
medical
姓名 / 年龄 / 时间 / 科室 / 疾病 / 症状 / 药品 / 剂量 / 检查
5 份 / 75 实体
患者、症状、诊断、检查、处方
完整应用闭环：实体识别 → 结构化 JSON 抽取 → 实体级严格匹配评测。所有数据为虚构合成信息，无隐私风险。
1.2 四种识别方案
方案
--method
说明
规则词典基线
baseline
正则 + 词典首次匹配，作为对照下界
上下文增强（本组规则方案）
enhanced（默认）
领域触发词 + 词典最长匹配 + 优先级重叠消解，解决短实体嵌套误判（「南京」⊂「南京大学」、「胃炎」⊂「慢性胃炎」），并能从「主诉 / 诊断 / 技能」等上下文抽取词典外新实体
领域预训练模型
pretrained
加载 ModelScope 现成领域权重直接推理
模型 + 规则融合（本组最终方案）
hybrid
规则高置信字段 > 模型与词典长度竞争的优先级融合，兼顾结构化稳定性与语义泛化
1.3 本组工作与贡献说明
- 设计并标注两个领域的合成数据集：8 份简历（124 实体）+ 5 份电子病历（75 实体），全部为虚构信息；
- 构建简历 10 类词典与病历 9 类词典，设计实体级严格匹配评测器（类型 + 起止位置完全一致）；
- 针对不同领域分别设计上下文触发词规则与重叠消解策略，使增强方案在两个领域均优于基线；
- 接入两个 ModelScope 领域预训练模型并完成标签映射、字符偏移校正、跨字段误判清洗，设计规则与模型的优先级融合策略；
- 实现双领域结构化输出、BIO 转换接口与领域自动识别，形成完整「识别 → 抽取 → 评测」应用闭环；
- 12 条独立测试样本（含词典外新词与边界情况）验证泛化能力，自动化测试覆盖全流程。
二、环境依赖与安装步骤
2.1 环境要求
- Python 3.9 及以上（已在 Python 3.13 验证）
- 基础运行零第三方依赖（--method baseline / enhanced 只用标准库），无需 GPU
- --method pretrained / hybrid 需额外安装深度学习依赖并下载模型权重（约 430 MB，CPU 可推理）
2.2 安装
git clone https://github.com/你的用户名/chinese-resume-medical-ner.git
cd chinese-resume-medical-ner

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 方式一：基础版（零第三方依赖，开箱即用）
pip install -r requirements-lite.txt

# 方式二：完整版（含预训练模型推理）
pip install -r requirements.txt
python scripts/download_models.py   # 从 ModelScope 下载两个领域模型到 models/
2.3 配置文件说明
文件
作用
config.json
active_domain 默认领域、domains 双领域配置（数据路径、词典、实体类别、结构化抽取器）、pretrained 现成模型 ID
src/config.py
读取 config.json，get_domain_config(domain) 返回指定领域绝对路径配置，支持环境变量覆盖
requirements.txt / requirements-lite.txt
完整版 / 基础版依赖清单
pyproject.toml
项目元数据、可选依赖组、pytest 配置
如需切换默认领域，把 config.json 中 active_domain 改为 "medical" 即可。
三、运行教程与使用说明
3.1 快速开始（PyCharm / 命令行均可）
# 示例识别 + 结构化输出 + 效果对比（默认简历领域，零依赖）
python main.py --demo

# 切换领域
python main.py --domain medical --demo

# 四种方案完整评测对比
python main.py --method all --eval

# 融合方案识别指定样本
python main.py --method hybrid --id R01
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
PyCharm 运行配置：Run Configuration → Python，Script path 选 main.py，Parameters 填 --demo（或 --method hybrid --samples），Working directory 填 $PROJECT_DIR$。
领域自动识别：未指定 --domain 时，程序按关键词自动判断输入属于简历还是病历（患者/主诉/诊断/处方 → medical；意向城市/教育经历/工作经历/技能 → resume），交互模式下逐条输入可自动来回切换。
3.2 运行测试
pip install pytest
pytest
未安装模型依赖或未下载权重时，预训练相关测试会自动跳过（pytest.skip），其余测试全部通过。当前共 10 项测试。
3.3 常见问题
问题
解决方法
提示 找不到配置文件 / 找不到数据文件
确认在项目根目录运行，且 config.json、data/raw/ 文件齐全
ModuleNotFoundError: No module named 'src'
确认直接运行 main.py 或 experiments/run_experiment.py，两者已自动加入 sys.path
Windows 控制台中文乱码
Settings → Editor → File Encodings 全设 UTF-8，或设置 PYTHONIOENCODING=utf-8
病历文本识别出的实体很少 / 结构化字段为空
未指定 --domain 时程序会按关键词自动识别领域；若显式传了 --domain resume 则不会自动切换，请去掉该参数或改为 --domain medical
交互模式粘贴整段简历后 location 吞掉整段文本
从 JSON 复制时会带字面 \n；程序已自动还原为真实换行。多行原文建议改用 python main.py --id R01 或 --samples 直接运行完整样本
运行 --method pretrained 提示未找到模型
先执行 python scripts/download_models.py；若提示缺依赖，执行 pip install -r requirements.txt
简历模型报 index out of range in self
scripts/download_models.py 已包含词表兼容补丁；若手动复制模型文件，请重新执行该脚本完成补丁
四、项目目录结构说明
chinese-resume-medical-ner/
├── README.md                       # 项目说明文档（本文件，作业必交）
├── config.json                     # 双领域配置 + 实体类别 + 预训练模型 ID
├── requirements.txt                # 完整依赖清单（作业必交）
├── requirements-lite.txt           # 基础版依赖（零第三方依赖）
├── pyproject.toml                  # 项目元数据、可选依赖与 pytest 配置
├── LICENSE                         # MIT 许可证
├── .gitignore / .env.example / .editorconfig / .gitattributes
├── main.py                         # 主入口：--domain 切换领域，支持自动识别
├── scripts/
│   └── download_models.py          # 从 ModelScope 下载领域模型（含词表兼容补丁）
├── src/
│   ├── __init__.py                 # 模块说明
│   ├── config.py                   # 配置加载与领域配置解析
│   ├── data_loader.py              # 标注数据加载、校验、BIO 转换
│   ├── ner.py                      # 规则基线与领域上下文增强方案
│   ├── pretrained_ner.py           # 预训练模型接入（标签映射/偏移校正/HybridNER 融合）
│   ├── extractor.py                # ResumeExtractor / MedicalRecordExtractor
│   └── evaluator.py                # 实体级严格匹配评测与结果导出
├── data/
│   ├── raw/
│   │   ├── resumes.json            # 简历：8 份 / 124 实体（字符级标注）
│   │   ├── lexicon.json            # 简历实体词典
│   │   ├── medical_records.json    # 电子病历：5 份 / 75 实体
│   │   ├── medical_lexicon.json    # 病历实体词典
│   │   └── test_samples.json       # 12 条独立测试样本（含词典外新词与边界情况）
│   └── processed/                  # 预处理中间产物（预留）
├── experiments/
│   ├── run_experiment.py           # 一键复现实验脚本（双领域 × 四方案）
│   └── results/                    # 实验结果样例（JSON + results_summary.md）
├── tests/
│   └── test_pipeline.py            # 10 项自动化测试
├── models/                         # 预训练模型权重（.gitignore 忽略，download_models.py 生成）
└── outputs/                        # 运行输出目录（预留）
五、实验结果样例展示
评测方式：实体级严格匹配（实体类型 + 起止位置完全一致）；复现命令 python experiments/run_experiment.py，完整数值见 experiments/results/results_summary.md。
场景一：简历信息提取（8 份简历 / 124 个实体）
方法
Precision
Recall
Micro-F1
Macro-F1
规则词典基线
0.9538
1.0000
0.9764
0.9801
上下文增强（本组规则方案）
1.0000
1.0000
1.0000
1.0000
领域预训练模型（现成权重）
0.7317
0.2419
0.3636
0.3243
模型 + 规则融合（本组最终方案）
1.0000
1.0000
1.0000
1.0000
场景二：医疗电子病历实体抽取（5 份病历 / 75 个实体）
方法
Precision
Recall
Micro-F1
Macro-F1
规则词典基线
0.9615
1.0000
0.9804
0.9804
上下文增强（本组规则方案）
1.0000
1.0000
1.0000
1.0000
领域预训练模型（现成权重）
0.8837
0.5067
0.6441
0.4401
模型 + 规则融合（本组最终方案）
1.0000
1.0000
1.0000
1.0000
结果解读：纯预训练模型分数低是真实结果而非异常——公开模型在自然叙述句上训练、类别体系与本任务不同，直接套「｜」分隔的结构化格式会掉点；这正体现了「领域适配 + 融合」的必要性，也是本组融合方案的立论依据。
结构化输出样例（python main.py --domain medical --id M01）
{
  "patient_name": "王芳",
  "age": "34岁",
  "visit_time": "2024年3月15日",
  "department": "呼吸内科",
  "symptoms": ["咳嗽", "发热", "咽痛", "胸闷"],
  "diagnoses": ["急性支气管炎"],
  "examinations": ["血常规", "胸部X线"],
  "prescriptions": [
    {"drug": "阿莫西林胶囊", "dosage": "0.5g"},
    {"drug": "布洛芬缓释胶囊", "dosage": "0.3g"}
  ],
  "entity_count": 15
}
独立样本测试（python main.py --samples）
12 条不参与标注集与词典构建的测试样本（S1/S2/S5–S8 简历、S3/S4/S9–S12 病历），覆盖词典内实体、词典外新词、嵌套歧义与多段经历等情况（数值为「关键实体命中数」）：
样本
场景与难点
规则词典基线
上下文增强
领域预训练模型
模型 + 规则融合
S1
简历：词典外学校/公司/技能（东南大学 / 小红书 / Go 等）
2/9
9/9
5/9
9/9
S2
简历：词典外公司/技能（大疆创新 / RTOS 等）
2/8
8/8
4/8
8/8
S3
病历：词典外科室/症状/诊断（皮肤科 / 急性荨麻疹）
3/8
8/8
5/8
8/8
S4
病历：多诊断与词典外症状（干眼症 / 视疲劳）
3/9
9/9
6/9
9/9
S5
简历：全词典内实体（回归验证，清华 / 字节跳动等）
10/10
10/10
4/10
10/10
S6
简历：嵌套歧义（意向城市「武汉」⊂「华中科技大学」）
8/9
9/9
6/9
9/9
S7
简历：英文技能含符号（C++ / Vue.js / Webpack）
7/10
10/10
3/10
10/10
S8
简历：大专学历与两段工作经历（美团 + 小米科技）
8/10
10/10
6/10
10/10
S9
病历：呼吸内科标准病例（含检查/处方词典内实体）
10/11
11/11
7/11
11/11
S10
病历：心血管慢病长诊断名（14 个关键实体）
14/14
14/14
8/14
14/14
S11
病历：消化内科含词典外症状（反酸 / 恶心）
12/12
12/12
7/12
12/12
S12
病历：内分泌科含词典外症状（多饮 / 多尿 / 体重下降）
9/10
10/10
6/10
10/10
说明：当前为小规模合成数据集，用于验证双领域方法的有效性与可复现性。扩展到真实数据时需重新运行脚本并更新报告数值。
六、预训练模型方案与后续微调方向
6.1 已接入的现成领域模型（--method pretrained）
领域
模型 ID（ModelScope）
结构
官方训练数据
官方 F1
简历
iic/nlp_lstm_named-entity-recognition_chinese-resume
char-BiLSTM-CRF
Resume（4,761 句）
94.18%
病历
iic/nlp_raner_named-entity-recognition_chinese-base-cmeee
StructBERT-CRF
CMeEE（3,000 句）
68.97%
src/pretrained_ner.py 完成三件事：
1. 将模型原始标签（简历的 NAME/ORG/TITLE/EDU/LOC、病历的 dep/dis/sym/dru/ite）映射为本项目的 10 类 / 9 类；其中简历 ORG 按所在行上下文细分为 SCHOOL / COMPANY；
2. 修正简历 BiLSTM 模型 [CLS] 占位导致的 +1 字符偏移，并清洗跨行、跨字段与首尾标点误判；
3. HybridNER 按「规则高置信字段（优先级 3）> 模型与词典长度竞争（优先级 2）」融合，既保留结构化字段抽取的稳定性，又用模型补出词典外语义实体。
6.2 后续可拓展：基于本组标注集微调
1. 使用 src/data_loader.py 的 to_bio() 将两领域标注转为 BIO 标签；
2. 按 config.json 的 model 配置（bert-base-chinese，max_seq_length=256，5 epochs，lr=5e-5）微调 BERT-CRF 序列标注模型；
3. 用 bio_to_entities() 解码后接入现有评测与结构化抽取流程，对比本 README 中的四种方案。

七、成员任务
成员:赵雨 彭家喻
任务：
数据标注与词典构建
识别方案设计（基线 / 上下文增强 / 融合）
预训练模型接入与适配
评测体系、结构化抽取与文档

八、作业要求对照检查表
作业要求
落实情况
代码托管至公开仓库并在作业中体现链接
⬜ 建仓后把链接填到文档顶部
README 含项目简介与功能说明
✅ 第一节
README 含环境依赖与安装步骤（requirements.txt）
✅ 第二节 + requirements.txt / requirements-lite.txt
README 含运行教程与使用说明
✅ 第三节
README 含项目目录结构说明
✅ 第四节
README 含实验结果样例展示
✅ 第五节
代码结构清晰、关键模块有功能注释
✅ src/ 各模块均含中文 docstring 与注释
可复现（按 README 能跑通并复现实验结果）
✅ main.py --demo 与 experiments/run_experiment.py 双领域均验证
禁止直接搬运未修改的开源项目
✅ 见「1.3 本组工作与贡献说明」，预训练模型仅作对比方案之一并完成领域适配
