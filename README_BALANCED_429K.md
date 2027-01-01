# Pan Balanced 429k Training Kit (`pan-clean-v5-balanced`)

严格零署名（CC0-1.0 / 美国联邦公有领域 / 过保公有领域）均衡版 Pan Edge NMT（`10L+1L Unshared SSRU, d=256, n_heads=4, d_ff=512, V=16,384, k=512 shortlist`）完整训练与评测套件。

> **`pan-v7-nextgen` 均衡扩容包（当前默认预构建）**：在 `clean-v6.1` 全量源池基础上，进一步纳入 `W3`（15,379 可用）、`colloquial_en_zh`（6,947）、八类已清洗合成语料 `data/parallel/synthetic_en_zh/`（172,208 入池，繁简保护校正 39 处）及 `bible_en_zh_clean.tsv`（2,508），合计 **`646,644`** 对唯一干净自然句（`<=192` token）与 **`18,358`** 对多义词典锚点。已重建 `data/train_v2_stage1_lex_warmup.tsv`（**560,000** 行，520,300 去重）、`data/train_v2_stage2_natural.tsv` 与 `data/mix/stage2.tsv`（**540,000** 行，512,017 去重，最高过采样 **`1.439×`**；五大域目标 token 占比均衡：`spoken_chat` `21.43%`、`news_long_complex_lit` `21.07%`、`general_pd` `19.37%`、`biz_ui_format_legal` `23.16%`、`academic_stem` `14.97%`），以及配套 `data/pan_12k_v3.*` 与 `data/shortlist_k512_12k_v3.json`。`data/429k/sources/`、旧 `16k` 词表/短名单和评测集不变。

**默认训练与自定义重建**：`bash scripts/train_v3_12k_dff768.sh` 与 `bash scripts/train_v2_two_stage_4080.sh` 直接使用已基于 `pan-v7-nextgen` 重建的两阶段训练集。如需重采样，运行 `python3 scripts/rebuild_v2_two_stage.py` 会按 `pan-v7-nextgen` 配额覆盖 `data/train_v2_stage1_lex_warmup.tsv`、`data/train_v2_stage2_natural.tsv`、`data/mix/stage2.tsv`、`data/mix/mix.json` 与 `data/sampling_config_v2.json`；若只需独立 380k Mix，仍可用 `python3 scripts/build_stage2_mix.py --output_dir work/mix-custom --colloquial`。

**口语源池更新**：预构建版仍基于 6,947 对口语增补。当前源池含 20,000 对；重新构建时两个阶段均各使用一遍过滤后的口语包，相应减少 `cc0_chat_social` 抽样，保留 560,000 / 540,000 行总量及口语领域配额。

## 1. 均衡包数据集构成（427,261 行）

| 源文件 (`data/429k/sources/`) | 独立行数 | 领域内容 | 版权状态 |
| :--- | :---: | :--- | :--- |
| `cc0_chat_social_50k.tsv` | 50,285 | Tatoeba CC0 全量 + 10 域现代口语与社交短帖 | CC0-1.0 |
| `pd_balanced_100k.tsv` | 98,881 | NIH MedlinePlus 健康科普 + NASA 科普 + Gutenberg 现代叙事 + USGPO 公共事务 | Public Domain |
| `train_97k_cleaned.tsv` | 77,431 | 商务 / 法务 / IT / UI / 物流 | CC0-1.0 / PD |
| `cc0_en_zh_201k.tsv` | 200,664 | arXiv CC0 学术摘要 | CC0-1.0 |

## 2. 预构建均衡训练集与采样配比

- **Stage 1 主训练集 (`data/train_balanced_stage1_320k.tsv`, 320,000 行)**：
  - 日常口语与社交：75,500（**23.59%**）
  - 四域公有领域（健康/科普/叙事/公文）：99,100（**30.97%**）
  - 商务/法务/IT/UI：77,700（**24.28%**）
  - arXiv 学术摘要：67,700（**21.16%**，严格控制在 ≤25% 上限内）
- **Stage 2 退火微调集 (`data/train_balanced_stage2_anneal_260k.tsv`, 260,000 行)**：
  - arXiv 下调至 **12.00%**，口语 30.00% + 四域公有 35.00% + 商务/IT/UI 23.00%。
- **自定义重采样**：`python3 scripts/rebuild_balanced_mix.py --w_arxiv 0.20 --total_rows 320000`

## 3. 清洗后的 5 域监控验证切片（0 泄漏）

`data/valid_slices/` 共 1,999 行，汇总至 `data/valid_balanced_clean.tsv`。另有 1,488 行独立评测集，其中长句切片为 495 行。与旧版比较时须固定同一版评测集。
- `valid_slice_1_ui.tsv`（300 行）：UI 按钮、短指令与占位符
- `valid_slice_2_chat.tsv`（400 行）：真实口语对话与现代社交短帖
- `valid_slice_3_ent_cli.tsv`（300 行）：实体名、IT / DevOps / CLI 术语
- `valid_slice_4_biz_legal_pd.tsv`（599 行）：商务/法务 + 健康/科普/叙事/公文
- `valid_slice_5_arxiv.tsv`（400 行）：arXiv STEM 学术摘要

## 4. 预构建词表与 Shortlist（已就绪，可直接开训）

- `data/pan_16k_balanced.model` / `.vocab`：`V=16,384` Unigram SentencePiece（在 320k 均衡集上训练，`pad=0, bos=1, eos=2, unk=3`，4 项烟雾校验全过）
- `data/shortlist_k512_balanced.json`：7,918 source entries，平均候选词表 `240.3 / 16384`（**68.2× LM-head 压缩**），held-out token 覆盖率 `79.28%`
- **`v3` 干净 12k 词表与 Shortlist**：`data/pan_12k_v3.model` / `.vocab`（`V=12,288, character_coverage=0.9995, max_sentencepiece_length=12, --clean_vocab_noise`，基于 `pan-v7-nextgen` 540k 纯自然句训练）+ `data/shortlist_k512_12k_v3.json`（`1,589.0 KB`, 5,601 source entries，基于 586,784 条唯一句对构建）；重建命令：`bash scripts/build_spm_and_shortlist_12k.sh`
- 如需自定义重训旧版 16k：`bash scripts/build_spm_and_shortlist.sh`

## 5. GPU 一键开训

Stage 1 默认使用 `--max_tokens "${MAX_TOKENS:-4096}"`（设 `MAX_TOKENS=0` 恢复固定 `batch_size=128`）、WSD（`--wsd_decay_ratio 0.4`）、`--decoder_lr_scale 0.5`、`--qat_start_ratio 0.90` 与新版稳定化默认开关（`--qk_norm`、`--learnable_qk`、`--rms_tied_head`、`--ssru_soft_bound`、`--decoder_res_scale`、`--depth_scaled_init`、`--qat_per_token`），峰值学习率 `5e-4`。Stage 2 继承检查点模型配置并在 `1e-4` 下退火（第 0 步即开启 QAT）。缺少这些字段的旧检查点保留原有计算公式；验证新架构（或 `v3` `V=12,288 + d_ff=768`）请从全新 Stage 1 启动。

| 脚本 / 阶段 | 规格 (`V` / `d_ff`) | 步数 | 峰值 LR | 预算与调度 | QAT 起点 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `scripts/train_balanced_429k_4080.sh` Stage 1 | `16k` / `512` | `25,000` | `5e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.90` |
| `scripts/train_balanced_429k_4080.sh` Stage 2 (`RUN_STAGE2_ANNEAL=1`) | `16k` / `512` | `5,000` | `1e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.0` |
| `scripts/train_v2_two_stage_4080.sh` Stage 1 (`lex_warmup`) | `16k` / `512` | `6,000` | `5e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | 关闭 |
| `scripts/train_v2_two_stage_4080.sh` Stage 2a (`natural`) | `16k` / `512` | `24,000` | `3e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.90` |
| `scripts/train_v2_two_stage_4080.sh` Stage 2b (`RUN_STAGE2B_POLISH=1`) | `16k` / `512` | `4,000` | `1e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.0` |
| `scripts/train_v3_12k_dff768.sh` Stage 1 (`lex_warmup`) | **`12k` / `768`** | `6,000` | `5e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | 关闭 |
| `scripts/train_v3_12k_dff768.sh` Stage 2a (`natural`) | **`12k` / `768`** | `24,000` | `3e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.90` |
| `scripts/train_v3_12k_dff768.sh` Stage 2b (`RUN_STAGE2B_POLISH=1`) | **`12k` / `768`** | `4,000` | `1e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.0` |

如需使用更新的配对第二阶段语料（`main` / `expanded` / `synthetic30`），见 [docs/STAGE2_MIXES.md](docs/STAGE2_MIXES.md)。

```bash
tar -xzf pan-complete-project-429k.tar.gz
cd pan
pip install -r requirements.txt

# 仅跑 429k Stage 1（25k steps）+ 5+3 切片自动评测：
bash scripts/train_balanced_429k_4080.sh

# 或启用 429k Stage 1 + Stage 2 退火微调（25k + 5k steps）：
RUN_STAGE2_ANNEAL=1 bash scripts/train_balanced_429k_4080.sh

# 或启动 v3（V=12,288 干净词表 + d_ff=768）两阶段训练：
EXTRA_TRAIN_ARGS="--compile" bash scripts/train_v3_12k_dff768.sh
```
