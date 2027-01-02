# Pan

[代码与训练脚本](https://github.com/AvrovaDonz2026/pan) · [模型卡与权重](https://huggingface.co/AvrovaDonz/Pan) · [Pan-Pretrain 英中语料](https://huggingface.co/datasets/AvrovaDonz/Pan-Pretrain)

Pan 是面向端侧 CPU 的轻量级英译中模型。它采用深瘦编码器和单层 SSRU 解码器，目标是在 4 核 CPU、单请求、`batch=1` 下达到每秒 1,000 个以上的输出 token，INT8 权重控制在 10–20 MB。

**CPU 推理**可直接下载 [ONNX Runtime 量化包](https://huggingface.co/AvrovaDonz/Pan/tree/main/onnx-u8)，无需 PyTorch 或 `ema.pt`。

**FP32 EMA**：[v7-12l-20k](https://huggingface.co/AvrovaDonz/Pan/tree/main/v7-12l-20k) 使用 20,000 对口语增补，在 Pan UI 和 FLORES-200 dev 上得分更高；[v7-12l](https://huggingface.co/AvrovaDonz/Pan/tree/main/v7-12l) 在复杂长句和 FLORES-200 devtest 上的 BLEU 更高。两版各有 1,436 万参数，词表均为 12,288，但词元编号不同。**权重、SentencePiece 和 Shortlist 必须取自同一版本目录**，无需下载训练语料。

历史基线 `mix-v1` 在 FLORES-200 dev 的 997 句上取得 BLEU 18.02、chrF++ 13.07。只需代码时，可运行 `GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/AvrovaDonz2026/Pan.git` 跳过大文件下载。

## 英译中质量基准：两代 12 层模型

### ONNX Runtime 动态量化（U8U8）

[两版量化包](https://huggingface.co/AvrovaDonz/Pan/commit/6566685520675b26bc450cc7a38809adee6fe2da)均在 FLORES-200 devtest 的 1,012 句上实测，使用各自的 Shortlist、单句贪心解码和 SacreBLEU 2.6.0（BLEU `tok:zh`）。差值为量化版减去同版本 FP32 EMA，按未舍入的分数计算。

| 量化包下载 | 完整包大小 | BLEU | Δ BLEU | chrF++ | Δ chrF++ |
|---|---:|---:|---:|---:|---:|
| [v7-12l](https://huggingface.co/AvrovaDonz/Pan/tree/main/onnx-u8/v7-12l) | 25.69 MiB | **19.69** | +0.05 | **14.05** | +0.11 |
| [v7-12l-20k](https://huggingface.co/AvrovaDonz/Pan/tree/main/onnx-u8/v7-12l-20k) | 25.68 MiB | 19.02 | −0.19 | 13.65 | −0.12 |

编码器的 74 个和解码器的 5 个常量权重矩阵乘法使用按输出通道量化的 `uint8` 权重和动态 `uint8` 激活。词嵌入与候选输出投影保留 FP32，量化后译文可能改变。表中体积包含推理脚本、词表和 Shortlist，不能直接与下文的纯 INT8 权重估算值比较。

请下载完整目录，`encoder.onnx` 和 `decoder_step.onnx` 共享同目录的 `embedding.bin`。安装 `numpy`、`sentencepiece` 和 `onnxruntime` 后，在包内运行 `python translate.py "The download should finish in about five minutes."`。输入超过 192 个词元时请先分句。

#### CPU 端到端推理速度

两版 U8U8 在 4 线程下均达到约 **705 个输出 token/s**，单句中位延迟为 **37–39 ms**。与同版本、同线程数的 FP32 相比，量化带来的吞吐提升在单线程下更大。

| 模型 | 线程 | FP32（tok/s） | U8U8（tok/s） | 吞吐提升 | U8U8（句/s） | U8U8 P50（ms） | U8U8 P95（ms） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v7-12l` | 1 | 523 | 656 | +25.42% | 21.89 | 41.30 | 85.61 |
| `v7-12l` | 4 | 614 | **706** | +15.00% | 23.54 | 38.81 | 84.56 |
| `v7-12l-20k` | 1 | 525 | 641 | +22.00% | 21.57 | 41.65 | 88.13 |
| `v7-12l-20k` | 4 | 627 | **704** | +12.24% | 23.70 | 37.05 | 82.21 |

- **环境**：Intel Core i5-10310U（4 核、8 个逻辑处理器），ONNX Runtime 1.32.0 `CPUExecutionProvider`，算子内 1 或 4 线程，算子间 1 线程。PyTorch 2.6.0 仅用于准备模型，不参与计时。发布脚本默认使用 1 线程。
- **样本**：从 FLORES-200 devtest 固定抽样（种子 42），每种配置预热 8 句，再用相同的 160 句交错测试两轮，`batch=1`。两版 U8U8 平均每句输入 35.82 个词元、输出 29.85 个词元。
- **计时**：从英文分词到中文译文输出，包含 Shortlist 构建和贪心解码，不含模型加载。吞吐按两轮总输出词元数除以总耗时计算，提升比例使用未舍入值。4 线程 U8U8 两轮速度波动较大：`v7-12l` 为 882 → 588 tok/s，`v7-12l-20k` 为 872 → 591 tok/s。

### FP32 EMA

**独立口语测试没有明确胜者。** 新版在 BMELD 上的 COMET 高 0.11 分，按对话做 10,000 次配对重采样，差值的 95% 置信区间为 [−0.44, +0.66]。其余四组 COMET 差值的置信区间也都包含零。

每格按 **`v7-12l` → `v7-12l-20k`** 排列，加粗较高的显示值；相同显示值不加粗，`—` 表示未测。

| 数据集 | 句段数 | BLEU | chrF++ | COMET × 100 |
|---|---:|---:|---:|---:|
| [BMELD 对话](https://github.com/XL2248/CPCC) | 1,370 | 10.20 → **10.40** | 8.51 → **8.72** | 66.98 → **67.09** |
| FLORES-200 devtest | 1,012 | **19.64** → 19.22 | **13.94** → 13.77 | **64.17** → 64.05 |
| [WMT24++](https://huggingface.co/datasets/google/wmt24pp) | 960 | 13.24 → **13.38** | 12.57 → **12.88** | 54.10 → **54.17** |
| [WMT25](https://github.com/wmt-conference/wmt25-general-mt) | 794 | 9.42 → 9.42 | 8.81 → **8.82** | 52.64 → **52.84** |
| FLORES-200 dev | 997 | 19.47 → **19.87** | 13.86 → **14.29** | — |
| Pan 聊天（内部验证） | 400 | 19.03 → **19.57** | **14.34** → 13.77 | 67.09 → **67.20** |
| Pan UI | 493 | 84.74 → **85.64** | 84.95 → **85.92** | — |
| Pan 实体 | 500 | 30.30 → **30.54** | 42.83 → **43.02** | — |
| Pan 复杂长句 | 495 | **27.75** → 27.01 | **25.87** → 25.82 | — |

- **权重与解码**：两版均用 12 层编码器和单层 SSRU，取第二阶段第 24,000 步的[已发布 FP32 EMA](https://huggingface.co/AvrovaDonz/Pan/commit/cc0ffba6fc8d53066f92f517d83cbccf9077d04c)，不启用假量化。使用各自的 Shortlist 单句贪心解码，输入和生成上限均为 192 个词元。BLEU（`tok:zh`）和 chrF++ 使用 SacreBLEU 2.6.0；[COMET](https://huggingface.co/Unbabel/wmt22-comet-da) 按句段取均值后乘 100。
- **口语与项目切片**：BMELD 按原作者的英译中方向筛选，从 1,466 句中排除与任一版训练集或验证集归一化英文重合的 96 句，保留 237 段对话。Pan 聊天来自验证集，不计入独立测试；UI、实体和复杂长句是项目内部专项测试。
- **WMT**：WMT24++ 排除标记的低质量源文。WMT25 将 87 篇文档按原文与人译的非空换行对齐，超长段切分翻译后拼回计分，并非官方人工排名。两套评测分别保留了 6 和 2 条与训练集归一化英文相同的样本。

## 第二阶段训练数据配比实验

**准备第二阶段训练数据**时，见[配比与复现指南](docs/STAGE2_MIXES.md)。主组只用原有语料，扩容组纳入全部 172,208 对新合成句，等长组用于比较相同句长和训练预算下的表现。这次重配直接使用已有英中句对，全程未调用教师模型或执行蒸馏。

| 本地配比 | 总行数 | 本批新增句对 | 新增行占比 | 新增目标 token 占比（含 EOS） |
|---|---:|---:|---:|---:|
| 主组 `main` | 400,000 | 0 | 0% | 0% |
| 扩容组 `expanded` | 452,208 | 172,208 | 38.08% | 28.69% |
| 等长组 `synthetic30` | 400,000 | 120,000 | 30.00% | 22.98% |

这三组配比均通过全量加载和两步 CPU 训练验证，尚未完成三组间的正式训练与翻译质量对比。上方的 12 层模型基准不属于这项配比实验。

## 工程目标与生产规格（`v2.1` vs `v3`）

| 核心维度 | 设计目标 | 参考结果与实现 |
| :--- | :--- | :--- |
| **INT8 权重体积** | 10–20 MB | **`v2.1`（`V=16k, d_ff=512`）11.01 MiB** · **`v3`（`V=12k, d_ff=768`）12.07 MiB** · 跨层共享低至 **7.88 MiB** |
| **`batch=1` 端侧吞吐** | 4 核 CPU >1,000 tok/s | 历史沙盒测试 1,704–3,103 tok/s。吞吐随处理器、线程配置和负载变化 |
| **训练语料** | 零署名可追溯英中平行语料 | [Pan-Pretrain](https://huggingface.co/datasets/AvrovaDonz/Pan-Pretrain) 提供源文件和清单，配比脚本记录逐行来源及分词长度 |
| **量化友好度** | 端到端 QAT | 按输出通道对称 INT8 权重 + 逐 token 动态 `quint8` 激活 STE QAT（支持延迟/分阶段切换）+ EMA |

| 生产配方 | 词表 / `d_ff` | 唯一参数量 | INT8 体积 | Embed 占比 | 11× FFN 占比 | `1L-Dec` INT8 | 验证集 ZH BF% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v2.1`（基线）** | `16,384` / `512` | `11.54M` | `11.01 MiB` | `36.3%` | `37.5%` | `0.75 MiB` | `0.764%` |
| **`v3`（推荐新训）** | **`12,288` / `768`** | **`12.66M`** | **`12.07 MiB`** | **`24.9%`** | **`51.3%` (+50%)** | **`0.94 MiB`** | **`0.986%`** |

> `v3` 使用 [build_spm_and_shortlist_12k.sh](scripts/build_spm_and_shortlist_12k.sh) 在包含 20,000 对口语增补的 `data/train_v2_stage2_natural.tsv`（540k 行，515,068 对去重，最高过采样 `1.402×`）上训练词表（`character_coverage=0.9995, max_sentencepiece_length=12, --clean_vocab_noise`），保留 2,982 个单字汉字，已同步至 [Pan-Pretrain](https://huggingface.co/datasets/AvrovaDonz/Pan-Pretrain) 的 `v3` 配置。详表见 [docs/ARCHITECTURE.md §5.6](docs/ARCHITECTURE.md)。`NMTConfig` 默认值仍为 `vocab_size=16384, d_ff=512`。**旧检查点须搭配原词表和短名单**，即使词表大小相同也不能直接换用新词元编号。

本次数据检查期间另跑了独立推理基准。Intel Core i5-10310U（8 个逻辑核，4 线程）、PyTorch 2.6.0 CPU、动态 INT8、10 层编码器和 1 层 SSRU、`batch=1`、输入和输出各 24 个 token、`shortlist_k=128` 下，两次测得 407.0 和 499.4 tok/s。与语料重建并行运行时另测得 141.3 tok/s，均低于目标。此项基准使用独立测试输入，无法据此比较三组训练语料。

## 为什么在 2026 年重做轻量级翻译模型

2019–2021 年的 [Bergamot](https://browser.mt/) 确立了端侧翻译的经典工程范式——**深编码器 + 极浅 SSRU 解码器 + 词法 Shortlist + INT8 GEMM**。Pan 在其基础上升级了四个关键维度：

| 演进维度 | 经典 Bergamot（2019–2021） | Pan（2026） | 工程收益 |
| :--- | :--- | :--- | :--- |
| **编码器微架构** | 6 层宽网络（`d=512`）、Post-LN、ReLU | **10–12 层深瘦网络**（`d=256, d_ff=512/768`）、Pre-RMSNorm + RoPE + SwiGLU + DeepNorm | 同样预算下更深的语义组合能力，权重严格对齐 64B Cache Line 与 SIMD 宽度 |
| **训练语料** | 教师模型生成译文 | 零署名 PD/CC0 平行语料与独立发布的八类合成句对 | 保留源文件和原始行号，可在相同长度下比较配比 |
| **解码器与并行度** | 2L SSRU 自回归 | **1L-SSRU + Shortlist**（默认稳态）/ **1-Step CTC** / **2-Step CTC-Refine** | 将串行 GEMV 压缩至单层或 1–2 步整句并行 GEMM |
| **量化与稳定化** | 训练后离线静态量化（PTQ） | **Per-Channel 权重 + 逐 token 激活 STE QAT** + QK-Norm + 归一化 Tied Head + WSD + EMA | 直接面向端侧 INT8 推理定型，收敛更稳 |

> `train.py` 新建模型默认启用每头 Q/K RMS 归一化（`--qk_norm`），可用 `--no-qk_norm` 关闭。续训沿用检查点配置，旧检查点缺少该字段时保持关闭。商用零署名语料白名单、`chrf_mbr` vs 非商用 `wmt22-cometkiwi-da` 合规边界与 13-word / 20-CJK-char 去污染规范见 [docs/DISTILLATION_AND_DATA.md](docs/DISTILLATION_AND_DATA.md)。

## 端到端系统架构与 `DeepThinNMT`

```mermaid
flowchart TB
    A["Pan-Pretrain 原有八个来源"] --> B["去重、评测隔离、检查分词长度"]
    B --> C["main · 400,000 行"]
    C --> D["保留 280,000 行，按源和目标长度替换其余行"]
    E["八类新合成句对"] --> D
    D --> F["synthetic30 · 400,000 行"]
    F --> G["加入剩余 52,208 对并打乱顺序"]
    G --> H["expanded · 452,208 行"]
    C --> I["train.py · 第二阶段监督训练"]
    F --> I
    H --> I
    I --> J["eval.py · 翻译质量与推理延迟"]
    I --> K["shortlist_and_quant.py · INT8 与候选词表"]
```

`model.py` 中的 `DeepThinNMT` 将大部分非词表参数集中到整句并行执行的深瘦编码器中，并在解码端提供三条可切换分支以覆盖不同的质量-延迟工作点：

```mermaid
flowchart TB
    SRC["源语言 Token 序列 (src_ids)"] --> EMB["共享词表嵌入 (V=16,384 或 12,288, d_model=256)"]
    EMB --> ENC["DeepThinEncoder: 10-12x ThinEncoderLayer (可选每 2 层权重共享)"]

    subgraph ENCDETAIL["ThinEncoderLayer 核心算子"]
        E1["Pre-RMSNorm -> MHA (d_head>=32, QK-Norm 可学习增益, RoPE)"]
        E2["Pre-RMSNorm -> SwiGLU FFN (d_ff=512/768) + DeepNorm 残差缩放 + 逐层 padding 归零"]
        E1 --> E2
    end

    ENC -.-> ENCDETAIL
    ENC --> MEM["编码器上下文表征 H_enc (L_src x 256)"]

    MEM --> B1["分支 A: 1L-SSRU + Lexical Shortlist (默认稳态)"]
    MEM --> B2["分支 B: 1-Step CTC (极致并行吞吐)"]
    MEM --> B3["分支 C: 2-Step CTC-Refine (并行草稿 + 条件精修)"]

    B1 --> B1D["单层自回归 SSRU (平滑更新 + 残差缩放) + Cross-Attn + 归一化 Tied Head / Shortlist"]
    B2 --> B2D["2x 上采样投影 + 1L 双向薄层 + Shortlist (含 blank_id) -> CTC 折叠输出"]
    B3 --> B3D["Step 1: CTC 并行草稿 -> Step 2: 1L 双向条件精修 (支持 Shortlist, 含 blank_id)"]

    B1D --> OUT["目标语言译文 (tgt_ids)"]
    B2D --> OUT
    B3D --> OUT
```

| 维度 | 经典 Bergamot (Tiny/Base) | Pan `1L-SSRU`（默认） | Pan `1-Step CTC` | Pan `2-Step CTC-Refine` |
| :--- | :--- | :--- | :--- | :--- |
| **编码器结构** | 6L, `d=256/512`, Post-LN, ReLU | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm | 10L, `d=256`, Pre-RMSNorm, RoPE, SwiGLU, DeepNorm |
| **解码器结构** | 2L SSRU（自回归） | **1L SSRU**（自回归 + KV 缓存） | 2× 上采样投影 + 1L 双向薄层（非自回归） | 1L 双向草稿 + 1L 条件精修（2 步） |
| **参数量 (`V=16k, ff=512`)** | ~15–20M | **11.54M**（INT8 `11.01 MB`） | **11.54M**（INT8 `11.01 MB`） | **12.33M**（INT8 `11.76 MB`） |
| **参数量 (`V=12k, ff=768`)** | — | **12.66M**（INT8 `12.07 MB`） | — | **13.64M**（INT8 `13.01 MB`） |
| **解码串行步数** | $L_{\text{tgt}}$ 步 | $L_{\text{tgt}}$ 步（单层极轻 GEMV） | **1 步**（整句并行 GEMM） | **2 步**（两次并行 GEMM） |
| **Shortlist 支持** | 强依赖 | 强依赖（`K=64–512`） | 支持（自动含 `blank_id=0`） | 推荐启用（自动含 `blank_id=0`，`lm_head` 降耗 10–18×） |
| **端侧 CPU 定位** | 行业基线 | **质量与延迟最均衡的首选方案** | **极限低延迟与吞吐上限** | 折中探索方案（填补 CTC 质量缺口） |

## 沙盒 2 核 CPU 实测基准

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

- **跨层权重共享（`--share_enc_layers`）**：`10L, V=16k, d_ff=512` 下 `ssru`/`ctc` 压至 `8.26M`（INT8 `7.88 MB`），`ctc_refine` 压至 `9.05M`（`8.63 MB`）；新模型默认保留每逻辑层独立 `RMSNorm`（`--unshared_enc_norms`）。
- **算子融合优化**：`F.rms_norm` 融合（PyTorch ≥2.4）+ CUDA Triton / CPU Hillis-Steele 并行 SSRU 扫描（CPU `B=16, T=192` 前后向 **`10.0×` 加速**：`1,634 ms → 163.4 ms`）。
- **Lexical Shortlist 离线压缩**（3,000 对 Zipf 合成语料）：Held-out Token 覆盖率 **`94.15%`**，平均候选表 `156.1 / 16384`，投影计算量压缩 **`105.0×`**。
- **三路解码器 QAT 冒烟收敛**（`d=128, 6L+1L`）：`ssru` Loss `4.74 → 3.74`、`ctc` `6.58 → 4.89`、`ctc_refine` `13.24 → 9.76`，零 NaN。

## 快速上手

### 1. 环境安装

```bash
# 核心最小依赖（torch + numpy，即可运行全部本地冒烟、QAT 与 INT8 测速）
pip install -r requirements.txt

# 生产全链路可选依赖（词表训练 / HF 语料与 FLORES-200 / LLM 蒸馏 / BLEU & chrF++ 评测）
pip install sentencepiece datasets openai sacrebleu
```

### 2. 1 分钟本地 CPU 冒烟与回归测试

```bash
./run_ab_experiment.sh --smoke                    # 全链路冒烟（无需外网/GPU）
python3 -m unittest discover -s tests -v          # 34 项 CPU 回归测试
python3 train_spm.py --audit_vocab data/pan_12k_v3.vocab
python3 bench_gpu_l2.py --analyze_only --repo_dir . --vocab_size 12288 --d_ff 768
python3 shortlist_and_quant.py --mode both --enc_layers 6 8 10 12 --decoders ssru ctc --vocab_size 16384 --shortlist_k 128
```

### 3. 当前推荐训练与配比工作流

**`v3` 配方（`V=12,288` 干净词表 + `d_ff=768`，推荐新训）**：

```bash
# 预构建的 data/pan_12k_v3.model 与 data/shortlist_k512_12k_v3.json 已随仓库提供；
# 如需在更新后的源池上重建词表与 shortlist：
bash scripts/build_spm_and_shortlist_12k.sh

# 启动两阶段训练（Stage 1 6k + Stage 2a 24k + 5+3 切片评测；支持透传 EXTRA_TRAIN_ARGS）：
EXTRA_TRAIN_ARGS="--compile" bash scripts/train_v3_12k_dff768.sh
```

**`v2.1` 配方（`V=16,384` + `d_ff=512`，兼容已发布 `mix-v1`）与 Stage 2 重配**：

```bash
bash scripts/train_v2_two_stage_4080.sh
```

保留第一阶段检查点和 v2.1 词表。下面的命令生成 38 万行 `work/mix/stage2.tsv` 和 `mix.json`，不覆盖原训练集。口语占 24%，arXiv 占 20%；W3 只替换 W2 重复抽样的部分。去掉 `--w3` 可构建对照组。`--held_out` 仅用于排除与额外评测集重合的源句。

加 `--colloquial` 可用 `data/parallel/colloquial_en_zh.tsv` 中的 20,000 对中英文俚语、谚语和日常聊天，替换三个口语池的重复抽样行，总行数不变。可单独使用，也可与 `--w3` 组合。`--held_out` 会排除匹配的增补句。增补包包含 Pan-Pretrain 已审校的合成语料和 Pan 原创口语句对（来源前缀 `original/`）。同名 JSON 逐行记录类别、来源、原行号和重点表达；不要将增补包与完整合成池直接拼接。

```bash
python3 scripts/build_stage2_mix.py --output_dir work/mix \
  --w3 data/sources/pan_pd_long_news_w3_17k.tsv --held_out "$EVAL_TSV"
```

使用八类新合成句对的 `main` / `expanded` / `synthetic30` 配对实验（`scripts/build_paired_stage2.py`），见 [docs/STAGE2_MIXES.md](docs/STAGE2_MIXES.md)。从零开始生成 PD/CC0 种子、清洗、LLM 蒸馏与 Colab A/B/C 淘汰赛，见 [docs/DISTILLATION_AND_DATA.md](docs/DISTILLATION_AND_DATA.md)。

### 4. 训练稳定性默认项与核心开关

三条主训练脚本（`scripts/train_balanced_429k_4080.sh` / `scripts/train_v2_two_stage_4080.sh` / `scripts/train_v3_12k_dff768.sh`）默认使用 `MAX_TOKENS=4096`（设 `MAX_TOKENS=0` 恢复固定 `batch_size=128`）、`--lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5`，延迟 QAT 起点 `0.90`，低学习率精修阶段起点 `0.0`。非有限 loss 立即中止，非有限梯度丢弃整次累积窗口并写入 `failure_forensics.pt`。

| 核心训练/稳定化开关 | 默认值（新模型） | 作用与兼容说明 |
| :--- | :---: | :--- |
| `--qk_norm` / `--learnable_qk` | 开启 / 开启 | 每头 Q/K RMS 归一化与可学习 Q 增益（`[0.25, 4]`，不衰减）；旧检查点缺失时默认关闭 |
| `--rms_tied_head` | 开启 | FP32 行归一化绑定输出头 + 共享标量温度（不衰减） |
| `--ssru_soft_bound` / `--decoder_res_scale` | 开启 / 开启 | SSRU 候选平滑上界 `u / sqrt(1 + mean(u²))` 与解码器三支路 `1 / sqrt(3 * dec_layers)` 缩放 |
| `--depth_scaled_init` / `--unshared_enc_norms` | 开启 / 开启 | 按分支深度缩放残差输出投影初始化；`--share_enc_layers` 下保留每逻辑层独立 `RMSNorm` |
| `--max_tokens`（别名 `--max-tokens`） | `0`（主训练脚本 `4096`） | 按每侧填充位置动态分批，替代固定 `--batch_size` |
| `--lr_schedule` / `--wsd_decay_ratio` | `cosine` / `0.2` | 支持 `wsd`（主训练脚本 `0.4`），搭配 `--encoder_lr_scale` / `--decoder_lr_scale` / `--embed_lr_scale` |
| `--qat_per_token` / `--qat_start_ratio` / `--qat_act_start_ratio` | 开启 / `0.85` / 未设 | 逐 token 动态 `quint8` 激活伪量化；可选分阶段 Weight-only → Weight+Activation 切换 |
| `--z_loss_weight` / `--health_gate_*` | `0.0` / 关闭 | 可选 FP32 logit Z-loss（验证集不计入）与早停健康闸门（触发写 `failure_forensics.pt`） |
| `--compile` / `--compile_mode` | 关闭 / `default` | 可选 `torch.compile` 融合前后向算子（切换 QAT 后自动重编译） |

### 5. 评测与 CUDA 快速解码

```bash
# 本地离线冒烟（16 条内置 EN-ZH 样例 + 动态 INT8）
python3 eval.py --dry_run --int8

# CUDA 单句 Triton SMEM 快速解码（支持 v3 12k 或 v2.1 16k；QAT 权重以 FP16 运行，去掉 --shortlist 即全词表）
python3 eval.py --checkpoint "$CHECKPOINT" --use_ema --device cuda --fast_decode \
  --spm_model data/pan_12k_v3.model --shortlist data/shortlist_k512_12k_v3.json \
  --input_tsv data/valid_balanced_clean.tsv --max_new_tokens 192 --report_json fast.json
```

`FLORES-200` 正式离线评测命令见 [docs/DISTILLATION_AND_DATA.md](docs/DISTILLATION_AND_DATA.md)。

## 目录结构

```text
pan/
├── README.md                    # 项目总览、架构对比、实测基准与当前快速上手
├── README_BALANCED_429K.md      # 429k / v2.1 / v3 训练套件与 pan-v7-nextgen（20k 口语）语料说明
├── AGENT.md                     # AI 协作契约、工程不变量与验证协议（Definition of Done）
├── requirements.txt             # 核心最小依赖（torch + numpy）与可选依赖分组
├── model.py                     # DeepThinNMT 核心实现（QATLinear / RMSNorm / RoPE / SSRU / CTC / 2-Step）
├── train.py                     # 训练与 QAT 入口（AMP / --max_tokens / WSD / 分阶段 QAT / Z-loss / --compile）
├── eval.py                      # 统一评测入口（BLEU/chrF++/COMET / FLORES-200 / --fast_decode / INT8）
├── train_spm.py                 # 16k/12k 共享 SentencePiece 训练、语料噪声清洗与 --audit_vocab 审计
├── shortlist_and_quant.py       # 词法对齐 Shortlist 构建、动态 INT8 量化与多深度 batch=1 测速
├── ada_ssru_smem.py             # 通用 CUDA Triton SMEM 融合 1L-SSRU 解码器（供 eval.py --fast_decode）
├── bench_ada_smem.py            # CUDA Triton SMEM + CUDA Graph + L2 Pinning 吞吐基准
├── bench_gpu_l2.py              # GPU L2 工作集驻留测算（支持 --vocab_size 与 --d_ff）
├── generate_seed_corpus.py      # 零署名种子生成与 PD 源编排、Stress Slices A/C 切分
├── prepare_corpus.py            # Q01-Q05 PD 严格清洗、去重与 13-word/20-CJK 去污染
├── expand_pd_sources.py         # Public Domain / CC0 英文源语料流式扩增
├── align_bilingual.py           # 双语平行句对齐工具
├── filter_with_llm.py           # 本地 vLLM 批量 LLM-as-a-Judge 语料精筛
├── distill_pipeline.py          # 多句 JSON Batch 蒸馏、Q06-Q12 校验、断点续传与 chrf_mbr 重排
├── run_ab_experiment.sh         # 三路解码器 A/B/C 淘汰赛编排脚本（--smoke 与 Colab 模式）
├── pan_phase2_colab.ipynb       # Phase 2 Colab GPU 交互手册
├── deep_thin_nmt_poc.py         # 单文件零依赖 PoC 基准
├── scripts/                     # 429k / v2.1 / v3 训练、12k/16k 词表与 Shortlist 构建、Stage 2 配比脚本
├── tests/                       # 34 项 CPU 回归测试（training_stability / paired_stage2 / train_spm）
└── docs/
    ├── ARCHITECTURE.md          # 深瘦编码器、微架构分析、算子融合、QAT 与词表选型（含 v3 A/B 实测）
    ├── ROADMAP.md               # Phase 1–4 研发路线图与定量验收闸门
    ├── STAGE2_MIXES.md          # 第二阶段配比、固定 SHA-256 与训练预算
    └── DISTILLATION_AND_DATA.md # 零署名 PD/CC0 数据合规、蒸馏与 Colab A/B/C 完整命令
```

## 延伸文档与协作

- **技术架构白皮书**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **研发路线图（Phase 1–4）**：[docs/ROADMAP.md](docs/ROADMAP.md)
- **第二阶段配比与复现指南**：[docs/STAGE2_MIXES.md](docs/STAGE2_MIXES.md)
- **零署名数据合规与蒸馏管线**：[docs/DISTILLATION_AND_DATA.md](docs/DISTILLATION_AND_DATA.md)
- **429k / v2.1 / v3 训练套件**：[README_BALANCED_429K.md](README_BALANCED_429K.md)
- **AI 协作与开发约定**：[AGENT.md](AGENT.md)

## 许可证

Copyright (c) 2026, CeChat and Avrova Donz

Pan 采用 [WTFPLNC v1（No Claude）](LICENSE)。除 Anthropic 和 Claude 外，任何人或组织均可自由使用、修改和分发本项目的代码与模型权重，包括用于商业用途。第三方语料和依赖仍遵循各自的许可条款。
