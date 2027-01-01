# Pan Balanced 429k Training Kit (`pan-balanced-429k-v1`)

严格零署名（CC0-1.0 / 美国联邦公有领域 / 过保公有领域）均衡版 Pan Edge NMT（`10L+1L Unshared SSRU, d=256, n_heads=4, d_ff=512, V=16,384, k=512 shortlist`）完整训练与评测套件。

> **v2.1 package:** `data/train_v2_stage1_lex_warmup.tsv` (395k lexical warm-up rows) and `data/train_v2_stage2_natural.tsv` (380k natural-sentence rows), built from a 494,305-pair source pool. The v2.1 tokenizer and shortlist are `data/pan_16k_v2.model` and `data/shortlist_k512_v2.json`. Run both stages and the 5+3 evaluations with `bash scripts/train_v2_two_stage_4080.sh`. Both 4080 scripts use `--max_tokens "${MAX_TOKENS:-4096}"`, `--lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5`, delayed per-token QAT (`--qat_start_ratio 0.90`; Stage 2 anneal / low-LR polish from step 0), and the new model stability defaults (`qk_norm`, `learnable_qk`, `rms_tied_head`, `ssru_soft_bound`, `decoder_res_scale`, `depth_scaled_init`, `qat_per_token`). When rebuilding Stage 2 TSVs, `scripts/rebuild_v2_two_stage.py` also filters leaked LLM edit-instruction targets via `is_edit_instruction_leak()`.

## 1. 数据集构成（零泄漏去重后总池 427,504 行）

| 源文件 (`data/sources/`) | 独立行数 | 领域内容 | 版权状态 |
| :--- | :---: | :--- | :--- |
| `cc0_chat_social_50k.tsv` | 50,286 | Tatoeba CC0 全量 + 10 域现代口语与社交短帖 | CC0-1.0 |
| `pd_balanced_100k.tsv` | 99,083 | NIH MedlinePlus 健康科普 + NASA 科普 + Gutenberg 现代叙事 + USGPO 公共事务 | Public Domain |
| `train_97k_cleaned.tsv` | 77,470 | 商务 / 法务 / IT / UI / 物流（已剔除 12,687 条破折号假模板与 21 条异常 UI） | CC0-1.0 / PD |
| `cc0_en_zh_201k.tsv` | 200,665 | arXiv CC0 学术摘要 | CC0-1.0 |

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

原 `valid_balanced_2k.tsv` 已剔除 148 条破折号假对话与 1 条异常 UI，并按 5 大能力切片重组为 `data/valid_slices/`（总计 2,000 行，同时汇总至 `data/valid_balanced_clean.tsv`）：
- `valid_slice_1_ui.tsv`（300 行）：UI 按钮、短指令与占位符
- `valid_slice_2_chat.tsv`（400 行）：真实口语对话与现代社交短帖
- `valid_slice_3_ent_cli.tsv`（300 行）：实体名、IT / DevOps / CLI 术语
- `valid_slice_4_biz_legal_pd.tsv`（600 行）：商务/法务 + 健康/科普/叙事/公文各 100 行
- `valid_slice_5_arxiv.tsv`（400 行）：arXiv STEM 学术摘要

## 4. 预构建词表与 Shortlist（已就绪，可直接开训）

- `data/pan_16k_balanced.model` / `.vocab`：`V=16,384` Unigram SentencePiece（在 320k 均衡集上训练，`pad=0, bos=1, eos=2, unk=3`，4 项烟雾校验全过）
- `data/shortlist_k512_balanced.json`：7,918 source entries，平均候选词表 `240.3 / 16384`（**68.2× LM-head 压缩**），held-out token 覆盖率 `79.28%`
- 如需自定义重训：`bash scripts/build_spm_and_shortlist.sh`

## 5. AutoDL / RTX 4080 一键开训

Stage 1 uses `--max_tokens "${MAX_TOKENS:-4096}"` (set `MAX_TOKENS=0` for fixed `batch_size=128`), WSD (`--wsd_decay_ratio 0.4`), `--decoder_lr_scale 0.5`, `--qat_start_ratio 0.90`, and the new stability defaults (`--qk_norm`, `--learnable_qk`, `--rms_tied_head`, `--ssru_soft_bound`, `--decoder_res_scale`, `--depth_scaled_init`, `--qat_per_token`), with peak LR `5e-4`. Stage 2 inherits the checkpoint's model config and anneals at peak LR `1e-4` with QAT enabled from step 0. Legacy checkpoints without those fields preserve their original equations; start from a fresh Stage 1 to test the new architecture.

| 脚本 / 阶段 | 步数 | 峰值 LR | 预算与调度 | QAT 起点 |
| :--- | :---: | :---: | :--- | :---: |
| `scripts/train_balanced_429k_4080.sh` Stage 1 | `25,000` | `5e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.90` |
| `scripts/train_balanced_429k_4080.sh` Stage 2 (`RUN_STAGE2_ANNEAL=1`) | `5,000` | `1e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.0` |
| `scripts/train_v2_two_stage_4080.sh` Stage 1 (`lex_warmup`) | `6,000` | `5e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | 关闭 |
| `scripts/train_v2_two_stage_4080.sh` Stage 2a (`natural`) | `24,000` | `3e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.90` |
| `scripts/train_v2_two_stage_4080.sh` Stage 2b (`RUN_STAGE2B_POLISH=1`) | `4,000` | `1e-4` | `MAX_TOKENS=4096` / WSD `0.4` / Dec `0.5×` | `0.0` |

如需使用更新的配对第二阶段语料（`main` / `expanded` / `synthetic30`），见 [docs/STAGE2_MIXES.md](docs/STAGE2_MIXES.md)。

```bash
tar -xzf pan-complete-project-429k.tar.gz
cd pan
pip install -r requirements.txt

# 仅跑 Stage 1（25k steps）+ 5+3 切片自动评测：
bash scripts/train_balanced_429k_4080.sh

# 或启用 Stage 1 + Stage 2 退火微调（25k + 5k steps）：
RUN_STAGE2_ANNEAL=1 bash scripts/train_balanced_429k_4080.sh
```
