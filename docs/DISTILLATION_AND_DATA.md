# 零署名语料管线、蒸馏与 A/B/C 实验指南

> 本文档从 [README.md](../README.md) 拆分，集中承载 **Public Domain / CC0 / 自合成零署名语料** 构建、句级词表训练/清洗审计、LLM 批量蒸馏提纯、Colab 三路解码器 A/B/C 淘汰赛以及离线评测命令。当前主线若直接复用已发布平行语料和 `v2.1` / `v3` 训练脚本，请返回 [README.md](../README.md) 或 [docs/STAGE2_MIXES.md](STAGE2_MIXES.md)。

---

## 1. 数据合规与评测隔离策略（Zero-Attribution PD / CC0）

`data/parallel/colloquial_en_zh.tsv` 是 20,000 对英中口语增补，前 6,947 对沿用原版，新增 13,053 对由 6.1-sol 分场景合成并交叉审校。同名 JSON 中 `original/v3/` 标记本轮来源。新增句对按双语去重并排除评测集重合；旧版与 `synthetic_en_zh` 共享部分语料，合并时须去重。

Pan 商用训练语料严格采用 **Public Domain / CC0 / 自合成零署名** 路线，不依赖 `OPUS-100` 作为默认商用主语料：

- **允许的商用零署名源语料**：
  1. **美国联邦政府作品（`17 U.S.C. § 105`）**：SEC EDGAR、Federal Register、USPTO、Caselaw Access Project。
  2. **公有领域开放语料库**：`PleIAs/common_corpus`（硬过滤至 `Public Domain / CC0`）、Harvard `institutional-books-hl`（PD）。
  3. **中国法律与官方文件**：依据《中华人民共和国著作权法》第 5 条（PRC Copyright Law Art. 5）不受保护的法律法规及官方文件。
  4. **自合成现代语料**：现代对话（dialogue）、UI 字符串与数值/占位符模板（由 `generate_seed_corpus.py` 多进程生成）。
- **商用蒸馏 QA 打分器约束**：
  - 默认商用安全打分器：内置零依赖 **`chrf_mbr`**（`--scorer chrf_mbr`）。
  - **`wmt22-cometkiwi-da` 为 `CC-BY-NC-SA`（非商用）**：**严禁用于商用训练数据筛选或蒸馏重排**。
  - **`wmt22-comet-da`（`Apache-2.0`）**：**仅限内部离线评测使用**。
- **评测集严格隔离**：`FLORES-200` 与 `WMT24++` 严格隔离为内部离线评测基准；通过 `prepare_corpus.py` 与 `distill_pipeline.py` 的 `--decontam_files` 执行 **13-word（EN）/ 20-CJK-char（ZH）n-gram 去污染**。

---

## 2. 端到端数据与蒸馏流水线（Step 0–5）

### Step 0：零署名种子语料生成与 PD 源编排（`generate_seed_corpus.py`）

多进程生成自合成现代对话 / UI 字符串 / 数值模板，并自动切分哈希零重叠的 Stress Slices A (`ui`) 与 C (`entities`)；同时支持查看或拉取已登记的 Public Domain 数据源：

```bash
# 快速冒烟并隔离压力测试集（实测 7,500 唯一行，0.0925s / 81,098.3 rows/s，0 SHA-256 重叠）
python3 generate_seed_corpus.py \
  --mvp_smoke \
  --workers 4 \
  --out_dir data/seeds_pd_smoke \
  --split_stress_eval

# 查看已登记的 Public Domain / CC0 语料源清单
python3 generate_seed_corpus.py --list_pd_sources
```

### Step 1：`Q01`–`Q05` 源语料清洗、去重与去污染（`prepare_corpus.py`）

默认强制启用 `--strict_pd_only`，执行古英语/OCR 过滤、规范化去重与 **13-word（EN）/ 20-CJK-char（ZH）n-gram 去污染**，并输出 JSON 审计报告（实测保留 `6,105/6,500` 条，`0.2817s` / `23,077.99 rows/s`）：

```bash
# 本地离线冒烟
python3 prepare_corpus.py --dry_run --output /tmp/pan_prepared_dry.tsv

# 严格 PD/CC0 模式清洗自合成种子并隔离评测/压力集
python3 prepare_corpus.py \
  --input data/seeds_pd_smoke/train_seeds.jsonl \
  --src_key src \
  --lang any \
  --domain auto \
  --strict_pd_only \
  --workers 4 \
  --decontam_files data/seeds_pd_smoke/eval_stress_slice_a_ui.jsonl data/seeds_pd_smoke/eval_stress_slice_c_entities.jsonl \
  --output data/train_src_only_pd.tsv \
  --report_json data/clean_report_pd.json
```

### Step 2：共享 SentencePiece 词表训练与质量审计（`train_spm.py`）

严格对齐 `DeepThinNMT` 特殊 Token ID 契约（`pad=0, bos=1, eos=2, unk=3`）。支持传统 `16k` 与新版干净 `12k`（`v3`）构建参数（`--max_sentencepiece_length`、`--clean_vocab_noise`、`--split_by_unicode_script`、`--split_by_number`、`--add_dummy_prefix`）以及独立 `--audit_vocab` 质量审计模式（纯标准库，无需安装 `sentencepiece` 或 `torch`）：

```bash
# 校验参数与 NMTConfig ID 契约（--dry_run 无需 sentencepiece 即可导出配置）
python3 train_spm.py \
  --input data/distilled_en_zh.tsv \
  --model_prefix data/pan_12k_v3 \
  --vocab_size 12288 \
  --character_coverage 0.9995 \
  --max_sentencepiece_length 12 \
  --clean_vocab_noise \
  --dry_run

# 审计已有 .vocab 文件的噪声与冗余构成（离线纯标准库）
python3 train_spm.py --audit_vocab data/pan_12k_v3.vocab

# 一键构建 v3 干净 12k 词表 + Stage1/Stage2 并集 k=512 shortlist（保留旧 16k 产物不变）
bash scripts/build_spm_and_shortlist_12k.sh

# 如需复现旧版 16k 联合 Unigram 词表
python3 train_spm.py \
  --input data/distilled_en_zh.tsv \
  --model_prefix data/spm_16k \
  --vocab_size 16384 \
  --model_type unigram \
  --character_coverage 0.9995
```

> **经验参数说明**：对中英共享 `V=12,288` 词表，`--character_coverage` 应保持 **`0.9995`**（`0.999` 会丢失 `Σ / Δ / 【 / 】 / ≤ / θ / 纺 / 浦 / 遂` 等常见字/符号，导致验证集 ZH byte-fallback 升至 `1.422%`）；`--max_sentencepiece_length` 取 **`12`**（`8` 会切碎约 2,000 个常见 9–12 字母英文词）。实测 A/B 数据见 [docs/ARCHITECTURE.md §5.6](ARCHITECTURE.md)。

### Step 3：多句 JSON Batch 蒸馏与 `Q06`–`Q12` 商用安全提纯（`distill_pipeline.py`）

先用离线 `--dry_run` 验证清洗、chrF-MBR 重排与 TSV/JSONL 导出闭环：

```bash
python3 distill_pipeline.py --dry_run --batch_sentences 4 --output_jsonl work/dry_ckpt.jsonl
```

生产蒸馏时，`distill_pipeline.py` 支持通过 OpenAI 兼容接口对接 **OpenCode Go**、**Command Code** 或本地 **vLLM / SGLang**，将 16 条源句打包为单次 JSON 请求以摊薄请求配额与延迟，并自动执行 RPM 限速、增量 JSONL 断点续传、`Q12` 实体/数字/占位符多重集守恒校验（`--check_must_preserve`）与 n-gram 去污染（`--decontam_files`）：

```bash
export OPENAI_API_KEY="<your_api_key>"

python3 distill_pipeline.py \
  --input data/train_src_only_pd.tsv \
  --api_base "https://<gateway-host>/v1" \
  --model "glm-5.3-flash" \
  --src_lang "English" \
  --tgt_lang "Chinese" \
  --batch_sentences 16 \
  --num_candidates 4 \
  --reasoning_effort low \
  --rpm 30 \
  --concurrency 4 \
  --extra_header "x-opencode-session: pan-distill-en-zh" \
  --scorer chrf_mbr \
  --check_must_preserve \
  --decontam_files data/seeds_pd_smoke/eval_stress_slice_a_ui.jsonl data/seeds_pd_smoke/eval_stress_slice_c_entities.jsonl \
  --output_tsv data/distilled_en_zh.tsv \
  --output_jsonl work/distill_en_zh_ckpt.jsonl \
  --report_json work/distill_report_en_zh.json \
  --resume
```

> 若网关无需自定义 Header，可省略 `--extra_header`。进程中断后重复执行上述命令，`--resume` 会自动跳过 `--output_jsonl` 中已完成的 `sample_id`。**严禁**在商用蒸馏管线中使用 `wmt22-cometkiwi-da`（`CC-BY-NC-SA` 非商用）。

### Step 4：Colab T4/L4 三路解码器 A/B/C 淘汰赛（`run_ab_experiment.sh`）

固定 `10L Enc (d=256, d_ff=512)`，在同份蒸馏语料与 16k 词表上依次完成 `ssru`、`ctc`、`ctc_refine` 的基础训练 + Per-Channel INT8 QAT 微调 + `eval.py` 统一评测：

```bash
DATA_TSV=/content/drive/MyDrive/pan/distilled_en_zh.tsv \
SPM_MODEL=/content/drive/MyDrive/pan/spm_16k.model \
VAL_TSV=/content/drive/MyDrive/pan/valid_en_zh.tsv \
OUT_DIR=/content/drive/MyDrive/pan/ab_exp_v1 \
./run_ab_experiment.sh
```

若仅需单路快速训练，也可使用 `colab run --gpu T4` 直接调用 `train.py`（默认启用 CUDA AMP，支持 EMA、QAT 与周期性 Checkpoint 保存）：

```bash
colab run --gpu T4 train.py -- \
  --mode train \
  --train_data data/distilled_en_zh.tsv \
  --spm_model data/spm_16k.model \
  --decoder ssru \
  --enc_layers 10 \
  --dec_layers 1 \
  --d_model 256 \
  --d_ff 512 \
  --batch_size 128 \
  --epochs 10 \
  --ema \
  --qat \
  --save_dir checkpoints/pan_10l_ssru
```

### Step 5：FLORES-200 离线质量与 INT8 延迟评测（`eval.py`）

`FLORES-200` 与 `WMT24++` 严格隔离为内部离线评测集，严禁混入训练集：

```bash
# 本地离线冒烟（16 条内置 EN-ZH 样例 + 动态 INT8）
python3 eval.py --dry_run --int8

# FLORES-200 devtest 正式评测（eng_Latn -> zho_Hans，加载 EMA + 动态 INT8）
python3 eval.py \
  --checkpoint /content/drive/MyDrive/pan/ab_exp_v1/ckpts/ssru_qat/best.pt \
  --use_ema \
  --spm_model /content/drive/MyDrive/pan/spm_16k.model \
  --flores200 \
  --flores_split devtest \
  --src_lang eng_Latn \
  --tgt_lang zho_Hans \
  --int8 \
  --report_json /content/drive/MyDrive/pan/ab_exp_v1/eval/ssru_flores200.json
```
