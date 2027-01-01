# Pan 第二阶段英中语料配比

独立的 380k 口语配方可用 `python3 scripts/build_stage2_mix.py --output_dir work/mix-chat --colloquial` 构建。20,000 对增补依次替换社交、第一波聊天和 v2.1 口语池的重复抽样，保留各池首次遍历。它不改变下列固定版本的配对实验。

要测试全部新增句对，比较 `main` 和 `expanded`。要固定每行的分词长度、批次形状和目标 token 数，比较 `main` 和 `synthetic30`。后两组保留完全相同的 280,000 行原有语料，区别在于扩容组多用 52,208 对新句对，并重新打乱了顺序。

| 输出目录 | 原有语料行数 | 新合成行数 | 总行数 | 不同句对 | 新合成行占比 | 新合成目标 token 占比 |
|---|---:|---:|---:|---:|---:|---:|
| `main` | 400,000 | 0 | 400,000 | 360,394 | 0% | 0% |
| `expanded` | 280,000 | 172,208 | 452,208 | 412,602 | 38.08% | 28.69% |
| `synthetic30` | 280,000 | 120,000 | 400,000 | 360,394 | 30.00% | 22.98% |

“新合成”只统计 Pan-Pretrain 中的 [八个合成语料文件](https://huggingface.co/datasets/AvrovaDonz/Pan-Pretrain/tree/fc55f9389aa278c5586d63ff03ad38bddeb234d1/data/parallel/synthetic_en_zh)。旧库中也有项目自撰和合成的句子。按 v2 分词器计算，新增句对平均有 20.7 个中文目标 token，保留的 28 万行原有语料平均有 31.7 个，均含 EOS。

这三组仅完成数据验证与两步 CPU 试跑。已发布的 [`mix-v1`](https://huggingface.co/AvrovaDonz/Pan) 使用早期 380,000 行 Mix 配比。它在 FLORES-200 dev 上的 BLEU 18.02、chrF++ 13.07 仅适用于该基线。

## 1. 下载输入

以下计数和校验值只适用于指定快照。仓库默认的 `data/sources/` 已更新为 clean-v6.1，原行号与抽样结果已变化；复现实验时请显式传入快照的 `--data_dir`，不要混用旧的 `lineage.tsv`。

在代码仓库根目录运行。构建脚本依赖 Python 3.10+ 和 SentencePiece。以下命令使用本次验证过的 [Pan-Pretrain 快照](https://huggingface.co/datasets/AvrovaDonz/Pan-Pretrain/tree/fc55f9389aa278c5586d63ff03ad38bddeb234d1)。已有该版本时，可将 `PAN_DATA` 设为快照根目录，跳过下载。

```bash
python3 -m pip install sentencepiece==0.2.3 huggingface_hub
export PAN_DATA="$PWD/work/Pan-Pretrain"
hf download AvrovaDonz/Pan-Pretrain --repo-type dataset \
  --revision fc55f9389aa278c5586d63ff03ad38bddeb234d1 --local-dir "$PAN_DATA" \
  --include 'data/sources/*.tsv' --include 'data/parallel/synthetic_en_zh/*.tsv' \
  --include 'data/valid_slices/*.tsv' --include 'data/eval_slice_*.tsv' \
  --include data/valid_balanced_clean.tsv --include data/pan_16k_v2.model
```

## 2. 构建并验证

将 `FLORES_DEV_TSV` 和 `FLORES_DEVTEST_TSV` 分别设为本地 FLORES-200 dev 和 devtest 文件路径。两者均为无表头 UTF-8 TSV，第一列为 `eng_Latn`，第二列为 `zho_Hans`，只用于排除重合内容。评测文本不随训练数据发布。

```bash
python3 scripts/build_paired_stage2.py \
  --data_dir "$PAN_DATA/data" \
  --synthetic_dir "$PAN_DATA/data/parallel/synthetic_en_zh" \
  --held_out "$FLORES_DEV_TSV" --held_out "$FLORES_DEVTEST_TSV" \
  --seed 42 --output_dir work/paired_stage2
```

[`build_paired_stage2.py`](../scripts/build_paired_stage2.py) 默认读取仓库的 `data/`，默认采样种子为 42。省略 `--synthetic_dir` 即只生成主组。输出目录须为空或尚未创建。若省略可重复的 `--held_out`，仍会检查内置验证集和评测切片，但不再检查额外指定的文件，抽样结果可能变化。

每组目录中的 `stage2.tsv` 为无表头英中训练文件。`lineage.tsv` 带表头，逐行给出源文件名（省略扩展名）、原始行号（从 1 开始）、源长度和含 EOS 的目标长度。根目录的 `mix.json` 记录输入和输出的 SHA-256、过滤计数、来源分布和等长替换情况。

本次使用 Python 3.13、SentencePiece 0.2.3 和 16,384 词的 `pan_16k_v2.model`。以下命令可在 Linux 上核对额外排除文件及输出的训练文件。

```bash
sha256sum "$FLORES_DEV_TSV" "$FLORES_DEVTEST_TSV" work/paired_stage2/*/stage2.tsv
```

| 文件 | SHA-256 |
|---|---|
| FLORES-200 dev（997 行） | `1d4001b7c90b9afaff334fbc01889051275f9a3a37b8967af54b4974859cef89` |
| FLORES-200 devtest（1,012 行） | `a2688959dcab5ab4082ed088d042a6b8cd98917b709bcc18f5426b25c8292efa` |
| `main/stage2.tsv` | `48d25300f5439f55e3b686033f85c51f37a7f934d997ebf277c43c885fcad647` |
| `expanded/stage2.tsv` | `70191633c280345e64e3454f0b6b0afd5f71675d991ab7d4cba7ead9a5c7db9c` |
| `synthetic30/stage2.tsv` | `b74e144a8120e3c72ad2425b909e6db0a3f3b951452a9df91bf32e8cb40c6237` |

## 3. 采样与隔离

| 主语料来源 | 主组行数 | 扩容组和等长组各自保留的行数 |
|---|---:|---:|
| `pd_balanced_100k` | 110,000 | 62,624 |
| `cc0_en_zh_201k` | 100,000 | 100,000 |
| `train_97k_cleaned` | 64,000 | 40,967 |
| `cc0_chat_social_50k` | 60,000 | 32,104 |
| `pan_pd_long_news_w2_17k` | 26,000 | 21,299 |
| `chat_v2_1_spoken_10k` | 16,500 | 12,600 |
| `chat_v2_wave1_10k` | 13,500 | 8,628 |
| `pan_stage1_dict_sent_10k` | 10,000 | 1,778 |

1. 先跨文件按归一化英文源句去重，排除与验证集、评测切片及额外排除文件重合的整句、连续 13 个英文词或 20 个汉字的片段。规则无法排除语义近重复。
2. 源长度和含 EOS 的目标长度均限制在 192 个 token 内，另检查两倍上采样时 CTC 是否有足够帧分隔相邻重复标签。旧库会过滤明显过短的译文，`train_97k_cleaned` 中含数字的同一英文模板最多保留三行。
3. 主组每个源池先无放回抽样，数量不足时每对最多再用一次。三组保留相同的 39,606 对重复样本。等长组只替换出现一次的非 arXiv 样本，优先选相近领域，严格匹配两侧分词长度。无法满足配额时脚本会报错。
4. 扩容组把同一批 280,000 行原有语料与通过过滤的全部新增句对合并。两个含新语料的组内，每个新句对最多出现一次。三组均未使用 W3、裸词条、Wikidata 或圣经选段。

## 4. 复用第一阶段检查点

三组均已在 CPU 上完整加载，逐行核对了来源与长度，并使用 10 层编码器和 1 层 SSRU 解码器各试跑两步。以下是正式对比时可用的训练参数。将 `STAGE1_CKPT` 设为同一份 v2.1 SSRU 第一阶段训练检查点，分别设置 `ARM=main`、`ARM=expanded` 或 `ARM=synthetic30`。已发布的 `mix-v1/ema.pt` 属于第二阶段结束后的推理权重。

```bash
python3 -m pip install -r requirements.txt
ARM=main
python3 train.py --mode train --decoder ssru \
  --train_data "work/paired_stage2/$ARM/stage2.tsv" \
  --valid_data "$PAN_DATA/data/valid_balanced_clean.tsv" \
  --spm_model "$PAN_DATA/data/pan_16k_v2.model" \
  --resume "$STAGE1_CKPT" --reset_scheduler --save_dir "work/ckpt/$ARM" \
  --max_len 192 --max_tokens 4096 --grad_accum 1 --max_steps 24000 --seed 43 \
  --lr 3e-4 --warmup_steps 600 --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5 \
  --label_smoothing 0.1 --ema --qat --qat_start_ratio 0.90
```

按上述设置模拟分批，假设没有跳过更新，主组和等长组每轮各 3,377 批，24,000 步各处理 81,808,634 个目标 token。扩容组每轮 3,645 批，预计处理 81,854,624 个目标 token，相差约 0.06%。相同训练预算下，三组的领域分布和第一阶段已见过的样本占比仍会变化，后续评测应同时报告分领域结果。
