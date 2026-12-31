[English](README.md) | [简体中文](README.zh-CN.md)

# CARD：面向立场检测的反事实增强推理与去偏

本仓库提供论文 *Target-Specific Stance Detection with Counterfactual Rewrites and Audited Rationales* 的数据下载指引与预处理脚本、运行与评测代码、配置与相关说明。

CARD 从情感倾向和文本复杂度两个维度改写训练帖子，同时尽量保持原始立场；
随后审查生成的理由是否存在偏见与事实不一致问题，并通过监督微调（SFT）与
直接偏好优化（DPO）训练立场检测模型。

## 环境依赖

- Python ≥ 3.10。安装 Python 依赖与 NLTK cmudict 语料：

  ```bash
  pip install -r requirements.txt
  python -m nltk.downloader cmudict
  ```

- 训练和本地测试集推理需要 GPU（Qwen3-8B 的 LoRA 训练可使用单张 32 GB 显存的
  GPU）；依赖 API 的阶段需要 OpenAI 兼容端点。

- 训练使用 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) 与
  [FlashAttention-2](https://github.com/Dao-AILab/flash-attention)；需单独安装
  LLaMA-Factory，并安装与本地 torch/CUDA 匹配的 `flash-attn`。

- 请在仓库根目录运行命令（`python -m card reproduce ...`），或以可编辑方式安装
  （`pip install -e .`）。

## 快速开始

按“数据”一节把原始数据放到 `data/raw/` 后，执行：

```bash
export MODEL_PATH=/path/to/Qwen3-8B

# 数据增强阶段的 API 配置
export CARD_API_BASE_URL="<openai-compatible-base-url>"
export CARD_API_KEY="<api-key>"
export CARD_BASE_MODEL="<base-model-id>"                 # 生成待审核候选响应的模型（sample-responses）
export CARD_REWRITE_MODEL="<rewrite-model-id>"           # 生成反事实改写的模型（rewrite）
export CARD_REVISION_MODEL="<revision-model-id>"         # 修订被拒绝推理链的模型（audit）
export CARD_JUDGE_MODEL="<judge-model-id>"               # 偏见与事实一致性评审模型（audit）
export CARD_SENTIMENT_MODEL="<sentiment-model-id>"       # 情感标注与情感过滤使用的模型（annotate-sentiment、rewrite）

# 依次执行四个阶段
bash scripts/run_pipeline.sh pstance prep
bash scripts/run_pipeline.sh pstance augment
bash scripts/run_pipeline.sh pstance train
bash scripts/run_pipeline.sh pstance validate
# 也可一次执行全部四步：
# bash scripts/run_pipeline.sh pstance all

# 可选：预览命令（只打印不执行）
DRY_RUN=1 bash scripts/run_pipeline.sh pstance prep
```

SemEval-2016 同理（`prep` 会从官方 Task A training/trial 文件生成
`results/sem16/prepared.jsonl`）：

```bash
bash scripts/run_pipeline.sh sem16 all
```

各阶段说明：

- `prep`（数据准备）：`verify-data` 校验原始数据并抽查复杂度评分，`build-test` 生成统一测试集 `test.csv`，`prepare-data` 生成待改写的训练池 `prepared.jsonl`。
- `augment`（数据增强），依次包含 6 个子阶段：
  - `annotate-sentiment`：为每条记录补齐情感标签
  - `rewrite`：按情感和复杂度两个维度生成反事实改写并做规则筛选
  - `compose-audit`：把每篇原帖与其通过筛选的改写组成待审核样本
  - `sample-responses`：让基础模型为每个样本采样多条候选推理链与答案
  - `audit`：由偏见与事实一致性评审模型审核推理链，并由修订模型修正被拒绝的推理链
  - `build-data`：汇总审核结果，生成 SFT/DPO 训练数据
- `train`（训练）：用 LLaMA-Factory 先在 SFT 数据上微调，再基于 SFT 得到的 LoRA 适配器继续训练 DPO。
- `validate`（评测）：`predict-local` 在测试集上做本地推理，`eval` 计算评测指标（输入含对应分组标签时可按情感与复杂度分组），`tables` 生成汇总表与复杂度分布图。

`annotate-sentiment`、`rewrite`、`sample-responses`、`audit` 默认调用上述 API；
其中 `sample-responses` 也可通过 `--local-model` 在本机 GPU 上运行（运行脚本在
设置 `SAMPLE_LOCAL_MODEL` 时自动传入）。运行脚本常用的可选变量为
`PREPARED_JSONL`、`WORKERS`、`SAMPLE_LOCAL_MODEL`、`LABEL_TSV` 与 `DRY_RUN`；
完整列表（包括自定义 `DATA_ROOT`、`TEST_CSV` 路径）见 `scripts/run_pipeline.sh`
头部注释。

## 数据

主要基准为 P-Stance 与 SemEval-2016；VAST 用于原始数据校验和复杂度分析，
不用于本流程的 SFT/DPO 训练。

请从官方来源下载原始数据集后放置到 `data/raw/`（`PStance/`、
`SemEval-2016/stance-data-all-annotations/data-all-annotations/`、`VAST/`）：

```bash
python scripts/download_data.py --data-root data --check
# 可选：将本地 SHA-256 哈希写入 data/checksums.sha256
# python scripts/download_data.py --data-root data --write-checksums
```

- **P-Stance**：https://github.com/chuchun8/PStance
- **SemEval-2016 Task 6**：
  https://www.saifmohammad.com/WebPages/StanceDataset.htm 与
  http://alt.qcri.org/semeval2016/task6/
- **VAST**：https://github.com/emilyallaway/zero-shot-stance

### 生成文件

- `build-test` 生成统一测试文件（`--with-complexity` 追加复杂度标签）。
- `prepare-data --benchmark pstance|sem16` 生成供数据增强阶段使用的 JSONL 训练池。

## 配置

流水线各阶段设置位于 `configs/pipeline/*.yaml`（全局默认值在
`configs/pipeline/default.yaml`），训练设置位于
`configs/llamafactory/*.yaml`。支持的 `CARD_*` 环境变量优先级高于 YAML。

API 端点、密钥与模型标识可在各 YAML 的 `api` 块中填写，或通过上面的环境变量
提供；建议使用环境变量，以免误将真实密钥提交到版本库。

## 评测

`predict-local` 在统一测试文件上执行本地推理并输出 prediction JSONL（可用
`--label-tsv` 附加分组标签）。`eval` 报告准确率、Favg、Rstd 以及各类别假阳性率；
`--include-neutral` 在三分类场景下将 Neutral 纳入 Rstd，`--group-key <field>`
输出分组指标（如情感或复杂度标签，详见 `--help`）。`tables` 输出汇总表与
复杂度分布图。

指标口径：

- **Favg**：`Favor` 与 `Against` 两类 F1 的宏平均（SemEval-2016 的 `Neutral` 不计入 Favg）。
- **Rstd**：每个子组内各类别召回率的总体标准差（ddof=0），再对各子组等权平均。
- **FPR**：在真实标签不为 `c` 的样本中，被预测为 `c` 的占比。
- **无法解析的预测**：保留在分母中，计为预测错误。

此外提供若干纯 CPU 辅助命令，用于配对 bootstrap、联合准确率与复杂度参考池
阈值核对（见 `python -m card reproduce --help`）。

## 复现说明

原始实验使用 GPT-5-mini、GPT-5 与 Gemini-3-flash-preview。若这些模型在你的 API
服务商处不可用，可配置兼容的替代模型；模型版本差异可能导致生成的数据与指标
有所不同。

## 许可证

Apache License 2.0 — 见 [LICENSE](LICENSE)。
