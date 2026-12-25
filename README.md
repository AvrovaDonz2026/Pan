# Pan

[代码与训练脚本](https://github.com/AvrovaDonz2026/pan) · [mix-v1 权重与分词器](https://huggingface.co/AvrovaDonz/Pan) · [Pan-Pretrain 英中语料](https://huggingface.co/datasets/AvrovaDonz/Pan-Pretrain)

只做推理时，无需下载训练语料。用 `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AvrovaDonz2026/pan.git` 获取代码，再按模型卡下载 step 24,000 的 FP32 EMA 权重及配套文件。下表的 INT8 体积是量化结果，不是该检查点的下载大小。

面向端侧 CPU 即时推理的新一代轻量级神经机器翻译（NMT）架构与全链路训练管线。

Pan 的工程目标明确而克制：在通用 4 核 CPU、单请求无批处理（`batch=1`）条件下实现 **>1,000 tok/s** 实时吞吐，将完整模型体积控制在 **10–20 MB（INT8）**，并通过**开源合规的多语言 LLM 序列级蒸馏**与 **Public Domain / CC0 / 自合成零署名语料**逼近大模型翻译质量，服务于浏览器扩展、本地桌面客户端及离线边缘设备。

| 核心维度 | 设计目标 | 当前沙盒 2 核 CPU 实测参考 |
| :--- | :--- | :--- |
| **INT8 权重体积** | 10–20 MB（`V=16,384`） | **8.50–12.26 MB**（跨层共享低至 **7.88 MB**） |
| **`batch=1` 端侧吞吐** | 4 核 CPU >1,000 tok/s | 1–2 核即达 **1,704–3,103 tok/s**（`B=32` 达 **11,776 tok/s**） |
| **云端高并发部署端** | **Intel Arc B580**（`18 MiB` L2 / `233 TOPS` INT8 XMX） | `export_b580.py`（`31adba9`）静态 W8A8：非共享 `10L+1L` = **`11.188 MiB`**（`8x64`/`16x64`，cos `0.999531`）；共享层 = **`8.009 MiB`**（最高 `32x64`，cos `0.998815`） |
| **语料与蒸馏数据合规性** | 商用零署名（Public Domain / CC0 / 自合成）+ 开源合规 LLM | `generate_seed_corpus.py` + `prepare_corpus.py`（`Q01`–`Q05` `--strict_pd_only`）+ `distill_pipeline.py`（`Q06`–`Q12` `--scorer chrf_mbr`） |
| **量化友好度** | 端到端 QAT 定型，零后训练大幅掉点 | 44 层 per-channel INT8 QAT 稳定收敛 |

## 为什么在 2026 年重做轻量级翻译模型

2019–2021 年的 [Bergamot](https://browser.mt/) 确立了端侧翻译的经典工程范式——**深编码器 + 极浅 SSRU 解码器 + 词法 Shortlist + INT8 GEMM**。但在 2026 年的硬件与模型生态下，传统 Bergamot 管线已出现明显的代际落差：

| 演进维度 | 经典 Bergamot（2019–2021） | Pan（2026） | 工程收益 |
| :--- | :--- | :--- | :--- |
| **编码器微架构** | 6 层宽网络（`d=512`）、Post-LN、ReLU | **10–12 层深瘦网络**（`d=256, d_ff=512`）、Pre-RMSNorm + RoPE + SwiGLU + DeepNorm | 同样预算下更深的语义组合能力，权重严格对齐 64B Cache Line 与 SIMD 宽度 |
| **语料合规与蒸馏** | 传统 NMT 教师 + 单路 Beam 译文 | **PD / CC0 / 自合成零署名源语料** + 开源合规 LLM（如 `GLM-5.3-Flash`）多句 Batch 蒸馏 + `Q01`–`Q12` 清洗 + 零依赖 **`chrf_mbr`** 共识重排 | 商用零署名无版权风险，消除多模态翻译歧义，显著降低小容量学生模型的学习熵 |
| **解码器与并行度** | 2L SSRU 自回归 | **1L-SSRU + Shortlist**（默认稳态）/ **1-Step CTC** / **2-Step CTC-Refine** | 将串行 GEMV 压缩至单层或 1–2 步整句并行 GEMM |
| **量化工作流** | 训练后离线静态量化（PTQ） | **44 层 Per-Channel INT8 QAT** + EMA + 动态/静态导出（含 `export_b580.py`） | 直接面向端侧与 B580 INT8 推理引擎定型，收敛更稳 |

> `train.py` 新建模型默认启用每头 Q/K RMS 归一化（`--qk_norm`），可用 `--no-qk_norm` 关闭。续训沿用检查点配置，旧检查点缺少该字段时保持关闭。

## 数据合规与评测隔离策略（Zero-Attribution PD / CC0）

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

## 端到端系统架构

Pan 将零署名语料生成、清洗去污、数据蒸馏、模型训练、量化压缩与多端推理导出打通为一条可断点续传的闭环流水线：

```mermaid
flowchart TB
    subgraph S0["0. 零署名种子语料与 PD 源 (generate_seed_corpus.py)"]
        Z1["PD/CC0 公共域 (17 U.S.C. § 105 / common_corpus / institutional-books-hl / PRC Art. 5)"] --> Z3["train_seeds.jsonl + 哈希隔离 Stress Slices A & C"]
        Z2["自合成现代对话 / UI 字符串 / 数值模板"] --> Z3
    end

    subgraph S1["1. 清洗与去污染 (prepare_corpus.py Q01-Q05)"]
        Z3 --> P1["--strict_pd_only + 脚本/古英语/OCR 过滤 + 规范化去重"]
        P1 --> P2["13-word / 20-CJK-char n-gram 去污染 (--decontam_files) + --report_json"]
    end

    subgraph S2["2. 开源合规蒸馏与 Q06-Q12 提纯 (distill_pipeline.py)"]
        P2 --> A2["多教师 / GLM-5.3-Flash 多句 JSON Batch 蒸馏 (--batch_sentences 16 --reasoning_effort low)"]
        A2 --> A3["RPM 限速器 + 增量 JSONL 断点续传 (--resume)"]
        A3 --> B1["启发式清洗 + Q12 实体/数字/占位符多重集守恒 (--check_must_preserve)"]
        B1 --> B2["商用零依赖 chrf_mbr 重排与低分过滤 (--scorer chrf_mbr)"]
        B2 --> B3["低熵伪平行训练集 (TSV / JSONL)"]
    end

    subgraph S3["3. 深瘦模型训练与量化感知微调 (train.py)"]
        B3 --> C1["DeepThinEncoder (10-12L, d=256, Pre-RMSNorm / RoPE / SwiGLU / DeepNorm)"]
        C1 --> C2["三路解码器训练 (1L-SSRU / 1-Step CTC / 2-Step CTC-Refine)"]
        C2 --> C3["Per-Channel INT8 QAT + EMA 权重平滑"]
    end

    subgraph S4["4. 词法压缩、端侧推理与 B580 导出"]
        C3 --> D1["shortlist_and_quant.py: 词法对齐 Shortlist + 动态 INT8 端侧 batch=1 (>1,000 tok/s)"]
        C3 --> D2["export_b580.py: 静态 W8A8 导出 + Intel Arc B580 18 MiB L2 驻留审计"]
    end
```

## `DeepThinNMT` 模型结构与解码器选型

`model.py` 中的 `DeepThinNMT` 将 65% 以上的非词表参数集中到整句并行执行的深瘦编码器中，并在解码端提供三条可切换分支以覆盖不同的质量-延迟工作点：

```mermaid
flowchart TB
    SRC["源语言 Token 序列 (src_ids)"] --> EMB["共享词表嵌入 (Vocab=16,384, d_model=256)"]
    EMB --> ENC["DeepThinEncoder: 10-12x ThinEncoderLayer (可选每 2 层权重共享)"]

    subgraph ENCDETAIL["ThinEncoderLayer 核心算子"]
        E1["Pre-RMSNorm -> MultiHeadAttention (n_heads=8, d_head=32, RoPE)"]
        E2["Pre-RMSNorm -> SwiGLU FFN (d_ff=512) + DeepNorm 残差缩放"]
        E1 --> E2
    end

    ENC -.-> ENCDETAIL
    ENC --> MEM["编码器上下文表征 H_enc (L_src x 256)"]

    MEM --> B1["分支 A: 1L-SSRU + Lexical Shortlist (默认稳态)"]
    MEM --> B2["分支 B: 1-Step CTC (极致并行吞吐)"]
    MEM --> B3["分支 C: 2-Step CTC-Refine (并行草稿 + 条件精修)"]

    B1 --> B1D["单层自回归 SSRU + Cross-Attn + Shortlist 投影 (K=64-256)"]
    B2 --> B2D["2x 上采样投影 + 1L 双向薄层 + Shortlist (含 blank_id) -> CTC 折叠输出"]
    B3 --> B3D["Step 1: CTC 并行草稿 -> Step 2: 1L 双向条件精修 (支持 Shortlist, 含 blank_id)"]

    B1D --> OUT["目标语言译文 (tgt_ids)"]
    B2D --> OUT
    B3D --> OUT
```

### 架构路线对比

| 维度 | 经典 Bergamot (Tiny/Base) | Pan `1L-SSRU`（默认） | Pan `1-Step CTC` | Pan `2-Step CTC-Refine` |
| :--- | :--- | :--- | :--- | :--- |
| **编码器结构** | 6L, `d=256/512`, Post-LN, ReLU | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm |
| **解码器结构** | 2L SSRU（自回归） | **1L SSRU**（自回归 + KV 缓存） | 2× 上采样投影 + 1L 双向薄层（非自回归） | 1L 双向草稿 + 1L 条件精修（2 步） |
| **参数量 (`V=16k`)** | ~15–20M | **11.54M**（非词表 ~7.4M） | **11.54M**（非词表 ~7.2M） | **12.33M**（非词表 ~7.9M） |
| **预估 INT8 体积** | ~16–22 MB | **11.01 MB** | **11.01 MB** | **11.76 MB** |
| **解码串行步数** | $L_{\text{tgt}}$ 步 | $L_{\text{tgt}}$ 步（单层极轻 GEMV） | **1 步**（整句并行 GEMM） | **2 步**（两次并行 GEMM） |
| **Shortlist 支持** | 强依赖 | 强依赖（`K=64–256`，消除词表瓶颈） | 支持（自动包含 `blank_id=0`，大词表下避免缓存抖动） | 推荐启用（支持两步共享 Shortlist 并自动包含 `blank_id=0`，`lm_head` 降耗 10–18×） |
| **长距语序重排（如 En↔Zh）** | 强 | **强**（自回归严格建模目标端依赖） | 中等（高度依赖蒸馏降熵） | 较强（第 2 步修正局部漏译与重复） |
| **端侧 CPU 定位** | 行业基线 | **质量与延迟最均衡的首选方案** | **极限低延迟与吞吐上限** | 折中探索方案（填补 CTC 质量缺口） |

## 沙盒 2 核 CPU 实测基准

以下均为已验证的沙盒环境实测结果（未外推至 4 核）：

- **测试环境**：Intel Xeon Platinum 8481C（沙盒 `2` 逻辑核，`threads=2`）、PyTorch `2.15.0+cpu`、动态 INT8 量化、`vocab=16384, d_model=256, n_heads=8, d_ff=512, dec_layers=1`、`batch=1`（`src=24 -> out=24`）、SSRU `shortlist_k=128`。

| Enc Layers | Decoder | 参数量 (M) | 预估 INT8 (MB) | Encoder (ms) | Decoder (ms) | 总延迟 (ms) | 吞吐 (tok/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | SSRU | 8.92 | 8.50 | 3.46 | 8.38 | 11.84 | 2,026.7 |
| 6 | CTC | 8.92 | 8.50 | 3.53 | 2.24 | 5.76 | 4,163.7 |
| 8 | SSRU | 10.23 | 9.76 | 4.42 | 8.57 | 13.00 | 1,846.8 |
| 8 | CTC | 10.23 | 9.75 | 4.63 | 2.21 | 6.84 | 3,509.6 |
| 10 | SSRU | 11.54 | 11.01 | 5.55 | 8.43 | 13.98 | 1,717.2 |
| 10 | CTC | 11.54 | 11.01 | 5.75 | 2.26 | 8.01 | 2,996.6 |
| 12 | SSRU | 12.85 | 12.26 | 6.81 | 8.35 | 15.16 | 1,582.7 |
| 12 | CTC | 12.85 | 12.26 | 7.81 | 2.62 | 10.43 | 2,301.7 |

### 关键组件实测结论

- **跨层权重共享（`--share_enc_layers`）**：10 层 Encoder 开启每 2 层共享后，`ssru` / `ctc` 参数量由 `11.54M` 压缩至 `8.26M`（预估 INT8 `7.88 MB`）；`ctc_refine` 参数量由 `12.33M`（`11.76 MB`）压缩至 `9.05M`（`8.63 MB`）。
- **Lexical Shortlist 离线压缩实测**（3,000 对双语 Zipf 合成语料，`top_k=24, global_top_k=48`）：Held-out Token 覆盖率 **`94.15%`**，平均句级候选表长度 `156.1 / 16384`，输出投影矩阵计算量压缩 **`105.0×`**。
- **三路解码器 QAT 冒烟收敛实测**（`d=128, 6L Enc + 1L Dec`，合成短语重排任务）：
  - `ssru`（含 EMA + Checkpoint 续训 + 44 层 per-channel INT8 QAT）：Loss `4.74 → 3.74`
  - `ctc`（含 `--qat` + `--share_enc_layers`）：Loss `6.58 → 4.89`
  - `ctc_refine`（含 `--qat` + `--bf16`）：联合 Loss `13.24 → 9.76`
  - 三路均在 CPU 上零 NaN 稳定收敛。
- **数据管线与 B580 静态 W8A8 导出实测**：
  - `generate_seed_corpus.py --mvp_smoke --workers 4 --split_stress_eval`：生成 **`7,500`** 条唯一记录，耗时 **`0.0925s`**（**`81,098.3 rows/s`**），`train_seeds.jsonl` 与 Stress Slices A & C 间 **`0`** 条 SHA-256 重叠。
  - `prepare_corpus.py`（`Q01`–`Q05`，`--strict_pd_only --workers 4 --decontam_files --report_json`）：保留 **`6,105/6,500`** 条，耗时 **`0.2817s`**（**`23,077.99 rows/s`**）。
  - `export_b580.py`（commit `31adba9`，Intel Arc B580 `18 MiB` 共享 L2）：非共享 `10L+1L` = **`11.188 MiB`**（可容纳 `8x64` / `16x64`，余弦相似度 **`0.999531`**）；开启 `--share_enc_layers` = **`8.009 MiB`**（最高可容纳 `32x64`，余弦相似度 **`0.998815`**）。

## 快速上手

### 1. 环境安装

```bash
# 核心最小依赖（torch + numpy，即可运行全部本地冒烟、QAT 与 INT8 测速）
pip install -r requirements.txt

# 生产全链路可选依赖（16k 词表 / HF 语料与 FLORES-200 / LLM 蒸馏 / BLEU & chrF++ 评测）
pip install sentencepiece datasets openai sacrebleu
```

### 2. 1 分钟本地 CPU 冒烟与 INT8 测速

一键跑通**语料准备 → 蒸馏 → 三路解码器 QAT 冒烟训练 → INT8 统一评测**全链路（无需 GPU 与外网）：

```bash
./run_ab_experiment.sh --smoke
```

也可以按模块单独运行单文件 PoC、模块化训练冒烟或 Shortlist / 多深度 INT8 延迟扫描：

```bash
# 单文件零依赖 PoC（合成短语重排收敛 + 10L SSRU vs CTC 动态 INT8 对比）
python3 deep_thin_nmt_poc.py \
  --mode both \
  --decoder compare \
  --enc_layers 10 \
  --dec_layers 1 \
  --d_model 256 \
  --d_ff 512 \
  --vocab_size 16384 \
  --shortlist_k 128 \
  --num_threads 4

# 模块化训练冒烟（1L-SSRU + EMA + QAT）
python3 train.py \
  --mode smoke \
  --decoder ssru \
  --enc_layers 6 \
  --dec_layers 1 \
  --d_model 128 \
  --d_ff 256 \
  --ema \
  --qat

# 构建词法 Shortlist 并执行 6L/8L/10L/12L × (SSRU, CTC) 动态 INT8 batch=1 扫描
python3 shortlist_and_quant.py \
  --mode both \
  --enc_layers 6 8 10 12 \
  --decoders ssru ctc \
  --vocab_size 16384 \
  --shortlist_k 128
```

### 3. 一条龙实战闭环（零署名种子生成 → `Q01`–`Q05` 清洗去污 → 16k 词表 → `Q06`–`Q12` 批量蒸馏 → 三路 A/B/C 淘汰赛 → FLORES-200 评测 → B580 导出）

#### Step 0：零署名种子语料生成与 PD 源编排（`generate_seed_corpus.py`）

多进程生成自合成现代对话 / UI 字符串 / 数值模板，并自动切分哈希零重叠的 Stress Slices A (`ui`) 与 C (`entities`)；同时支持查看或拉取已登记的 Public Domain 数据源（US Federal Gov `17 U.S.C. § 105`、`PleIAs/common_corpus`、Harvard `institutional-books-hl`、PRC Art. 5）：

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

#### Step 1：`Q01`–`Q05` 源语料清洗、去重与去污染（`prepare_corpus.py`）

默认强制启用 `--strict_pd_only`，执行古英语/OCR 过滤、规范化去重与 **13-word（EN）/ 20-CJK-char（ZH）n-gram 去污染**，并输出 JSON 审计报告（实测 `6,105/6,500` 条保留，`0.2817s` / `23,077.99 rows/s`）：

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

#### Step 2：训练 16k 共享 SentencePiece 词表（`train_spm.py`）

严格对齐 `DeepThinNMT` 特殊 Token ID 契约（`pad=0, bos=1, eos=2, unk=3`），构建 `vocab_size=16384` 双语联合词表：

```bash
# 先校验参数与 NMTConfig ID 契约（--dry_run 无需训练即可导出配置）
python3 train_spm.py \
  --input data/distilled_en_zh.tsv \
  --model_prefix data/spm_16k \
  --vocab_size 16384 \
  --dry_run

# 正式训练 16k 联合 Unigram 词表（En+Zh 推荐 character_coverage=0.9995）
python3 train_spm.py \
  --input data/distilled_en_zh.tsv \
  --model_prefix data/spm_16k \
  --vocab_size 16384 \
  --model_type unigram \
  --character_coverage 0.9995
```

#### Step 3：多句 JSON Batch 蒸馏与 `Q06`–`Q12` 商用安全提纯（`distill_pipeline.py`）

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

> 若网关无需自定义 Header，可省略 `--extra_header`。**商用合规警告**：商用蒸馏请始终使用内置零依赖 `--scorer chrf_mbr`；`wmt22-cometkiwi-da` 为 `CC-BY-NC-SA`（非商用），**严禁用于商用训练数据筛选**；`wmt22-comet-da`（`Apache-2.0`）仅限内部离线评测使用。进程中断后重复执行上述命令，`--resume` 会自动跳过 `--output_jsonl` 中已完成的 `sample_id`。

#### Step 4：Colab T4/L4 三路解码器 A/B/C 淘汰赛（`run_ab_experiment.sh`）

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

#### 训练稳定性与批次大小

- 新训练默认峰值学习率为 `5e-4`，预热占总步数的 5%，可用 `--warmup_steps` 覆盖。AdamW 使用 `betas=(0.9, 0.95)`，共享词表、偏置和归一化参数不做权重衰减。继续旧训练会恢复原优化器。切换阶段时用 `--reset_scheduler` 重建优化器和学习率计划。
- `--max_len` 限制分词后每侧的长度，超长句对整对跳过。CTC 还会排除帧数不足以分隔相邻重复标签的句对。加载日志会列出各类过滤数量。
- `--max_tokens 4096`（也可写作 `--max-tokens 4096`）按填充后的长度动态分批，替代固定句数。SSRU 每批满足 `B × max(源长, 目标长 + 1) ≤ 4096`，CTC 按上采样后的帧数计算。单条样本超过预算时会报错。默认值 `0` 沿用 `--batch_size`。训练和验证都按有效目标 token 加权，SSRU 计入 EOS。指定 `--max_steps` 后以成功更新次数为准。
- 429k 和 v2.1 的 4080 脚本默认使用 4096 的预算。可设 `MAX_TOKENS=0` 恢复每批 128 句。v2.1 的 Stage 1、2a、可选 2b 峰值学习率依次为 `5e-4`、`3e-4`、`1e-4`。
- 训练日志包含有效目标 token 数、最大绝对 logit 和裁剪前的梯度范数。非有限 loss 会立即中止训练。遇到非有限梯度时会丢弃整次累积，保持模型、优化器、EMA 和调度步数不变。指定 `--save_dir` 后可在其中查看最近的 `failure_forensics.pt`。

CPU 回归测试可运行 `python3 -m unittest discover -s tests -v`，无需下载语料。

#### 可选：重配 v2.1 第二阶段语料

保留第一阶段检查点和 v2.1 词表。下面的命令生成 38 万行 `work/mix/stage2.tsv` 和 `mix.json`，不覆盖原训练集。口语占 24%，arXiv 占 20%；W3 只替换 W2 重复抽样的部分。去掉 `--w3` 可构建对照组。`--held_out` 仅用于排除与额外评测集重合的源句。

```bash
python3 scripts/build_stage2_mix.py --output_dir work/mix \
  --w3 data/sources/pan_pd_long_news_w3_17k.tsv --held_out "$EVAL_TSV"
```

将第二阶段 `--train_data` 指向生成的 TSV，使用 `--resume` 加载预热权重并指定 `--reset_scheduler`。对照实验两组均用 `--lr 3e-4 --max_steps 24000 --seed 43 --qat --qat_start_ratio 0.75`。
#### Step 5：FLORES-200 质量与 INT8 延迟评测（`eval.py`）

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

**CUDA 单句翻译**：安装 Triton 后，单层 SSRU 可用 `--fast_decode` 捕获编码与解码图。编码器使用 FP32，解码器使用 FP16，QAT 检查点以浮点权重运行，不模拟量化。候选词表按句更新，去掉 `--shortlist` 即使用全词表。CPU、INT8 和 CTC 请沿用默认路径。首次捕获有额外开销，FP16 译文可能与 FP32 不同。

```bash
python3 eval.py --checkpoint "$CHECKPOINT" --use_ema --device cuda --fast_decode \
  --spm_model data/pan_16k_v2.model --shortlist data/shortlist_k512_v2.json \
  --input_tsv data/valid_balanced_clean.tsv --max_new_tokens 192 --report_json fast.json
```

#### Step 6：Intel Arc B580 静态 W8A8 导出与 `18 MiB` L2 驻留审计（`export_b580.py`）

面向云端 Intel Arc B580 部署端执行静态 W8A8 校准导出与 L2 Cache 驻留审计（commit `31adba9`）：

```bash
# 非共享 10L+1L 干跑审计（11.188 MiB，可容纳 8x64 / 16x64，cosine sim 0.999531）
python3 export_b580.py --dry_run --output_dir work/b580_unshared

# 跨层共享 10L+1L 干跑审计（8.009 MiB，最高可容纳 32x64，cosine sim 0.998815）
python3 export_b580.py --dry_run --share_enc_layers --output_dir work/b580_shared
```

## 目录结构

```text
pan/
├── README.md                    # 项目总览、架构图、实测基准与一条龙快速上手
├── AGENT.md                     # 面向 AI 编程助手的仓库约定、契约与冒烟清单
├── requirements.txt             # Python 依赖（核心最小依赖 + 可选分词/语料/蒸馏/评测分组）
├── generate_seed_corpus.py      # 零署名多进程种子生成（UI/实体/对话/技术）与 PD 源编排、Stress Slices A/C 切分
├── prepare_corpus.py            # Q01-Q05 多进程 PD 严格清洗、古英语/OCR 过滤、去重、13-word/20-CJK 去污染与报告
├── train_spm.py                 # 16k 双语共享 SentencePiece 词表训练与 NMTConfig ID 契约校验
├── distill_pipeline.py          # OpenAI 兼容多句 JSON Batch 蒸馏、Q06-Q12 校验、断点续传与零依赖 chrf_mbr 重排
├── model.py                     # DeepThinNMT 核心实现（ThinEncoderLayer / SSRU / CTC / 2-Step / QATLinear）
├── train.py                     # 训练与 QAT 入口（AMP、长度分桶、EMA、Checkpoint 续训）
├── eval.py                      # 统一评测入口（BLEU/chrF++/COMET、FLORES-200 离线隔离评测、动态 INT8 batch=1）
├── shortlist_and_quant.py       # 词法对齐 Shortlist 构建、动态 INT8 量化与多深度 batch=1 测速
├── export_b580.py               # Intel Arc B580 静态 W8A8 校准导出、18 MiB L2 驻留审计与 OpenVINO 参考
├── run_ab_experiment.sh         # 三路解码器 A/B/C 淘汰赛一键编排脚本（--smoke 与正式 Colab 模式）
├── pan_phase2_colab.ipynb       # Phase 2 Colab GPU 训练、蒸馏与 FLORES-200 评测交互手册
├── deep_thin_nmt_poc.py         # 单文件零依赖 PoC（合成重排收敛验证 + INT8 延迟对比）
└── docs/
    ├── ARCHITECTURE.md          # 深瘦编码器、CPU 微架构分析、解码器选型、PD/CC0 合规与蒸馏/QAT 设计
    └── ROADMAP.md               # Phase 1–4 分阶段研发路线图（直至原生 Go/C++/WASM 与 B580 引擎）
```

## 延伸文档与协作

- **深度架构与硬件微架构分析**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — 详述 GEMM vs GEMV、L2 Cache 驻留、4 核 CPU 线程同步开销、PD/CC0 数据合规策略及为何放弃多步扩散解码。
- **分阶段研发路线图（Phase 1–4）**：[docs/ROADMAP.md](docs/ROADMAP.md) — 从 PyTorch 验证、零署名 PD/CC0 蒸馏到原生 Go/C++/WASM 端侧推理引擎与 Intel Arc B580 的里程碑规划。
- **AI 协作与开发约定**：[AGENT.md](AGENT.md) — 供 Coding Agent 快速掌握仓库模块职责、验证命令与修改约束。

## 许可证

Copyright (c) 2026, CeChat

Pan 采用 [WTFPLNC v1（No Claude）](LICENSE)。除 Anthropic 和 Claude 外，任何人或组织均可自由使用、修改和分发本项目的代码与模型权重，包括用于商业用途。第三方语料和依赖仍遵循各自的许可条款。
