# Pan 技术架构白皮书

> **文档版本**：v2.3（2027-01-01）｜**代码基线**：`AvrovaDonz2026/pan`（`generate_seed_corpus.py` / `prepare_corpus.py` / `train_spm.py` / `distill_pipeline.py` / `model.py` / `train.py` / `eval.py` / `shortlist_and_quant.py` / `ada_ssru_smem.py` / `bench_ada_smem.py` / `bench_gpu_l2.py`）  
> **目标规格**：通用 4 核 CPU、`batch=1` 实时吞吐 **>1,000 tok/s**、单语对 INT8 体积 **10–20 MB**，以 **Public Domain / CC0 / 自合成零署名语料** 与现代多语言 LLM 序列级蒸馏逼近大模型翻译质量。

---

## 1. 深瘦编码器与 `DeepThinNMT` 模型拓扑

> **核心结论**：在 6–9 MB 非词表参数预算下，将编码器从「浅宽（`6L × 512`）」重构为「深瘦（`10–12L × 256`）」，可把中英等长距语序重排压力完全吸收到高算术强度的编码阶段，使 `1L` 极浅解码器或单步并行 CTC 在不明显掉点的前提下成立。

### 1.1 `DeepThinNMT` 内部张量流图

下图完整映射 `model.py` 中 `DeepThinNMT` 的前向计算图，包含词表共享初始化、Pre-RMSNorm + RoPE + SwiGLU + DeepNorm 编码栈、可选跨层参数共享，以及 `ssru` / `ctc` / `ctc_refine` 三条可切换解码分支：

```mermaid
flowchart TB
    SRC["src_ids: [B, T_src]"] --> EMB["Tied Embedding: [V=16384 / v3: 12288, 256] (std=0.02, pad_id=0 归零)"]
    EMB --> H0["源端隐藏态: [B, T_src, 256]"]

    subgraph ENC["Deep & Thin Encoder (默认 N=10 层, 可选 share_enc_layers 每 2 层共享权重)"]
        direction TB
        H0 --> N1["Pre-RMSNorm"]
        N1 --> MHA["Multi-Head Attention (8 Heads × d_head=32) + QK-RMSNorm (可学习每头增益) + RoPE"]
        MHA --> R1["DeepNorm 残差叠加: x + (1/sqrt(2N)) · Attn"]
        H0 --> R1
        R1 --> N2["Pre-RMSNorm"]
        N2 --> FFN["SwiGLU FFN: w_gate_up(256→1024/1536) → SiLU·Up → w_down(512/768→256)"]
        FFN --> R2["DeepNorm 残差叠加: x + (1/sqrt(2N)) · FFN"]
        R1 --> R2
        R2 --> LOOP{"循环执行 N 次 (逐层 padding 归零; share=True 时默认独立 encoder_norms)"}
        LOOP --> ENORM["enc_norm (RMSNorm) → enc_out: [B, T_src, 256]"]
    end

    ENORM --> BRANCH{"decoder_type 路由"}

    subgraph B1["分支 A: ssru (默认稳态, 1L 自回归)"]
        direction TB
        KV["预计算 Cross-Attn K/V 缓存 (GEMM)"]
        TGT["tgt_in_ids → Tied Embed: [B, T_tgt, 256]"] --> D1["Pre-RMSNorm → SSRU 遗忘门递归 (FP32, 候选 u 平滑上界 u/√(1+mean(u²)))"]
        D1 --> D2["Pre-RMSNorm → Cross-Attn (QK-Norm + KV 缓存) + SwiGLU FFN (三支路残差均乘 1/√(3N_dec))"]
        KV --> D2
        D2 --> DN1["dec_norm → [B, T_tgt, 256]"]
        DN1 --> SL["归一化 Tied lm_head (γ·E/‖E‖₂) / Lexical Shortlist (K=64–512)"]
        SL --> OUT1["SSRU Logits: [B, T_tgt, V 或 K]"]
    end

    subgraph B2["分支 B: ctc (极限吞吐, 1-Step 并行)"]
        direction TB
        UP1["ctc_upsample_proj (2×): [B, 2·T_src, 256]"] --> CL1["ctc_layers (ThinEncoderLayer + RoPE, res_scale=1.0)"]
        CL1 --> DN2["dec_norm → Tied lm_head"]
        DN2 --> OUT2["Step-1 Logits: [B, 2·T_src, V] → ctc_collapse"]
    end

    subgraph B3["分支 C: ctc_refine (2-Step 迭代精修)"]
        direction TB
        UP2["Step 1: _ctc_step1 → h1 + logits1"] --> ARG["topk(logits1.detach, k=4) 软概率加权嵌入反馈 → draft_emb"]
        UP2 --> CAT["concat([h1, draft_emb]): [B, 2·T_src, 512]"]
        ARG --> CAT
        CAT --> FUSE["refine_fuse (512→256) → refine_layers (RoPE) → refine_norm"]
        FUSE --> OUT3["Step-2 Logits: [B, 2·T_src, V] → ctc_collapse"]
    end

    BRANCH -- "ssru" --> KV
    BRANCH -- "ssru" --> TGT
    BRANCH -- "ctc" --> UP1
    BRANCH -- "ctc_refine" --> UP2
```

### 1.2 深瘦编码器的核心工程组件

Pan 编码器抛弃了原始 Transformer 与初代 Bergamot 的 Post-LN / 绝对正弦位置编码 / ReLU FFN 组合，改用面向深度收敛与端侧 SIMD 友好的现代轻量模块：

1. **深度优先的参数分配**：Transformer 单层参数量按 $O(d_{\text{model}}^2)$ 增长，按层数 $N$ 线性增长。将 `d_model` 从 `512` 减半至 `256` 后，单层参数量压缩至原来的 $1/4$（仅 `0.656M`），同等参数预算即可堆叠 `10–12` 层深度，充分完成跨语言句法重排与多跳（multi-hop）语义路由。
2. **Pre-RMSNorm**：去除 LayerNorm 的均值中心化步骤，仅保留均方根归一化，减少一次全局归约（reduction）与访存带宽占用；同时保证 10–12 层深网络在前向与反向传播中的梯度通畅。编码器在进入及离开每一层时显式清零填充位置（`masked_fill(padding, 0)`），防止 padding query 经过 `RMSNorm` / 注意力漂移后污染激活量化范围与 QAT。
3. **RoPE（旋转位置编码）**：直接对 `Q/K` 施加相对位置复数旋转，不引入额外可学习位置表参数，具备良好的长句外推能力，并同步复用于 `ctc` / `ctc_refine` 上采样后的 `2·T_src` 序列（预计算缓存长度 `max_len * ctc_upsample`）。
4. **SwiGLU FFN（`d_ff = 2 × d_model = 512` 默认；`v3` 配方扩容至 `3 × d_model = 768`）**：在窄维度下提供比 ReLU 更强的非线性门控特征选择；实现上将 `w_gate` 与 `w_up` 融合为单次线性投影 `w_gate_up`（`256 → 1024` 或 `v3` 下 `256 → 1536`），减少一次 GEMM/GEMV 调度开销。
5. **DeepNorm 残差缩放**：为避免 10–12 层深瘦编码器在训练初期出现激活方差膨胀，编码层残差支路显式乘以 $\alpha = \frac{1}{\sqrt{2N_{\text{enc}}}}$（`N=10` 时 $\alpha \approx 0.2236$），大幅降低学习率 Warmup 调参敏感度。`SSRUDecoderLayer` 的递归、交叉注意力与 FFN 三条残差支路同步乘以 $\frac{1}{\sqrt{3N_{\text{dec}}}}$（`--decoder_res_scale`，不缩放缓存的递归状态）。
6. **权重共享与初始化约束**：
   - **Tied Embeddings All**：源词表、目标词表与 `lm_head` 共享同一份 `[V, d_model]` 矩阵（`V=16,384, d=256` 仅占 `4.19M` 参数），初始化采用 `N(0, 0.02^2)` 并强制将 `pad_id=0` 行清零，防止初始 Logits 方差过大导致梯度尖峰。
   - **可选跨层参数共享（`share_enc_layers=True`）**：每 2 层编码器共享一组物理权重（10 层逻辑深度仅存 5 组物理层），可将 `10L-SSRU` / `10L-CTC` 总参数从 `11.54M` 压至 `8.26M`（INT8 约 `7.88 MB`），面向 <8 MB 超轻量客户端或嵌入式 MCU 场景。
   - **独立每层 `RMSNorm`（`unshared_enc_norms=True`）**：开启 `share_enc_layers=True` 时新模型默认将归一化参数迁至每逻辑层独立的 `encoder_norms`（`10L, d=256` 下较共享 norm 仅多出 `2,560` 个参数，不保留无用的内部 `norm1`/`norm2`），以缓解谱半径累积并归入 encoder `no_decay` 参数组；缺失该字段的旧共享检查点默认回退 `False`，保持 `strict=True` 兼容加载。
   - **深度缩放输出初始化（`depth_scaled_init=True`）**：新模型默认按分支深度缩放残差输出投影权重——编码器 / CTC / Refinement 层的 `o_proj`、`w_down` 乘以 `(2L)^-0.5`，SSRU 解码器的 `ssru.proj.weight`、`cross_attn.o_proj.weight`、`ffn.w_down.weight` 乘以 `(3L)^-0.5`，同时保持 `ssru.proj.bias` 遗忘门偏置为 `1.0`；旧检查点缺失该字段时默认为 `False`。

### 1.3 硬件 SIMD 与 Cache Line 对齐原则

Pan 的每一项张量维度均为 **32 与 64 的整数倍**，消除 x86-64 与 ARM64 向量化内核中的标量尾部循环（tail loop）：

| 维度参数 | Pan 默认值 | 硬件微架构对齐意义 |
| :--- | :---: | :--- |
| `d_model` | `256` | INT8 下单行恰好 `256 B = 4 × 64 B`（4 条完整 Cache Line），对齐访问零跨行惩罚 |
| `n_heads` | `8` | 4 核 CPU 上每核恰好分配 2 个 Head，负载均衡无余数 |
| `d_head` | `32` | FP32 下占 `128 B`（4× AVX2 YMM / 2× AVX-512 ZMM / 8× NEON）；INT8 下占 `32 B`（1× AVX2 / 2× NEON） |
| `d_ff` | `512`（`v3`: `768`） | 融合 `w_gate_up` 输出 `1024`（`v3`: `1536`），完美匹配 AVX-512 `VNNI (vpdpbusd)` 与 ARM64 `I8MM (SMMLA)` 微核分块 |
| `vocab_size` | `16,384`（`v3`: `12,288`） | 配合词法 Shortlist 裁剪至 `K=64–512`（64 对齐），使输出层 GEMV 完整驻留 L1d/L2 Cache |

---

## 2. `batch=1` CPU 微架构分析与解码器选型

> **核心结论**：在端侧 4 核 CPU `batch=1` 实时翻译中，编码器是计算受限的高密度 GEMM，而自回归解码器是带宽受限的低算术强度 GEMV；因此必须把计算尽量留在编码器，并将解码器每步工作集锁死在单核 L2 Cache（`< 0.85 MB`）内，同时明确放弃高 FLOPs 的多步离散扩散方案。

### 2.1 `batch=1` CPU 微架构执行对比图

```mermaid
flowchart TB
    subgraph S1["阶段 1: Deep & Thin Encoder (整句 GEMM, 4 核并行)"]
        direction LR
        E_IN["输入矩阵 X: [24, 256]"] --> E_OP["4 核按输出通道分块并行 GEMM (算术强度 ~48 Ops/Byte)"]
        E_OP --> E_CACHE["10 层权重 ~6.56 MB 常驻共享 L3, 喂饱 AVX2/VNNI/NEON 流水线"]
    end

    subgraph S2["阶段 2A: 1L-SSRU + Shortlist (单核 L2 驻留 GEMV)"]
        direction LR
        R_IN["单步向量 x_t: [1, 256]"] --> R_OP["单核内联执行 (规避 2–5 μs 多核 Barrier 同步开销)"]
        R_OP --> R_CACHE["1L SSRU (~0.79 MB) 锁死 L2 + Shortlist K=128 (~33 KB) 锁死 L1d"]
    end

    subgraph S3["阶段 2B: 1-Step CTC (全程 GEMM, 4 核并行)"]
        direction LR
        C_IN["2× 上采样矩阵: [48, 256]"] --> C_OP["单步整句并行 GEMM (彻底消灭 GEMV 与串行长尾)"]
        C_OP --> C_CACHE["理论吞吐 2–3× 于 SSRU (依赖 LLM 单模态蒸馏压低条件熵)"]
    end

    subgraph S4["反面对照: 多步离散扩散 / 迭代 NAT (T ≥ 8, 明确否决)"]
        direction LR
        D_IN["每步全序列 [L, 256] × T 次迭代"] --> D_OP["每步执行双向自注意力 + FFN (总 FLOPs 为 1L-SSRU 的 4–10×)"]
        D_OP --> D_CACHE["重复流式扫描权重驱逐 L2 + T 次全序列同步 → 4 核 CPU 延迟全面劣势"]
    end

    S1 --> S2
    S1 --> S3
    S1 -. "架构淘汰" .-> S4
```

### 2.2 算术强度与 L2/L3 Cache 工作集测算

设权重矩阵 $W \in \mathbb{R}^{M \times K}$（INT8 占 $MK$ 字节）：
- **编码器（GEMM）**：整句输入 $X \in \mathbb{R}^{L \times K}$（典型 $L=24$），权重每加载一次复用 $L$ 次，算术强度约 $2L \approx 48\text{ Ops/Byte}$，受制于 SIMD 峰值算力。
- **自回归解码器（GEMV）**：每步输入仅 $x_t \in \mathbb{R}^{1 \times K}$，算术强度骤降至 **~2 Ops/Byte**，完全受制于缓存/内存带宽。

以默认配置（`10L Enc + 1L SSRU, d=256, d_ff=512, V=16,384`，总计 `11.54M` 唯一参数 / `11.01 MiB` INT8）测算工作集：

| 模块 | 唯一参数量 | INT8 体积 | 缓存驻留行为（主流 4 核 CPU） |
| :--- | :---: | :---: | :--- |
| 单层 `ThinEncoderLayer` | `0.656M` | **~0.63 MiB** | 逐层流式执行，单层完全驻留 L2/L3 |
| 10 层编码器合计 | `6.559M` | **~6.25 MiB** | 整套编码器常驻 4 核共享 L3（4–16 MB），零 DRAM 抖动 |
| **1L `SSRUDecoderLayer`** | `0.788M` | **~0.75 MiB** | **整层解码器常驻单核 L2/SLC**，24 步自回归几乎零主存访问 |
| 词法 Shortlist (`K=128`) | `0.033M` | **~32 KiB** | **完全常驻 L1d Cache**（32–64 KiB） |
| 全词表 `lm_head` (`V=16,384`) | `4.194M` | ~4.00 MiB | 若无 Shortlist，每步扫描 4 MiB 将直接驱逐 L2 中的解码器权重 |

**`v3` 预算重分配对照（`10L+1L SSRU, d=256, d_ff=768, V=12,288`，实测自 `bench_gpu_l2.py --analyze_only --vocab_size 12288 --d_ff 768`）**：

| 模块 | 唯一参数量 | INT8 体积 | 占总参比 / 缓存驻留 |
| :--- | :---: | :---: | :--- |
| 10 层编码器（含 `enc_norm`） | `8,525,056` | **8.13 MiB** | `67.4%`（常驻共享 L3） |
| **1L `SSRUDecoderLayer`** | `984,577` | **0.94 MiB** | `7.8%`（仍可完整驻留单核 L2） |
| Embed / Tied LMHead (`V=12,288`) | `3,145,728` | **3.00 MiB** | **`24.9%`**（较 `v2.1` 的 `36.3%` 释放 `1.05M` 槽位） |
| Hot Set (`Enc + Dec + SL512`) | `9,640,705` | **9.19 MiB** | `FP16` 下 `18.39 MiB`；`1L-Dec + SL128` 约 `0.97 MiB` |
| **完整模型（unique）** | **`12,655,361`** | **`12.07 MiB`** | `11× SwiGLU FFN` 容量 **`+50%`**（占比升至 **`51.3%`**） |

### 2.3 线程同步开销与四类解码路线对比

在 `batch=1` 下，一次 `256 × 256` INT8 GEMV 仅需 `65,536` 次乘加，单核 AVX2/VNNI 执行耗时仅 **~1–2 μs**；若强行触发 4 核 OpenMP `parallel for`，线程唤醒与 barrier 同步开销（约 `2–5 μs`）反而大于计算本身。因此原生引擎对编码器采用 **4 核输出通道分块并行**，对 1L-SSRU 解码步内的小矩阵 GEMV、RMSNorm 与逐元素门控则采用 **单核内联执行 + 持久化无锁 WorkerPool**。

| 解码方案 | 核心机制 | `batch=1` 4 核 CPU 表现 | 沙盒实测参考（2 核 Xeon 8481C, PyTorch INT8, `src=24→24`） | 工程定位 |
| :--- | :--- | :--- | :--- | :--- |
| **`1L-SSRU + Shortlist`** | 遗忘门递归取代自注意力；Cross-Attn K/V 编码后一次性预计算；Shortlist 裁剪输出层 | 工作集 `< 0.85 MB` 锁死 L2，长距语序重排稳健 | 10L 总延迟 `13.98 ms`（Enc `5.55 ms` + Dec `8.43 ms`），`1,717 tok/s` | **默认生产主力**（质量/延迟帕累托最优） |
| **`1-Step CTC`** | `2×` 线性上采样 + 1L 双向薄层，单步并行输出并折叠 Blank/重复 | 全程 100% GEMM，消灭串行长尾；依赖蒸馏降熵 | 10L 总延迟 `8.01 ms`（Enc `5.75 ms` + Dec `2.26 ms`），`2,997 tok/s` | **极限低延迟 / 超高吞吐分支** |
| **`2-Step ctc_refine`** | Step 1 生成离散草稿并查表反馈至 `refine_fuse`，Step 2 执行 1L 双向精修 | 仅 2 次并行 GEMM，可修复单步 CTC 局部漏词/重复 | 10L 参数 `12.33M`（INT8 `11.76 MiB`），延迟介于 CTC 与 SSRU 之间 | **质量-吞吐折中探索分支** |
| **多步离散扩散 ($T \ge 8$)** | $T=8\text{–}16$ 步 Mask-Predict / 离散去噪 | 总 FLOPs 为 1L-SSRU 的 **4–10×**，缓存抖动严重 | 不立项 | **明确否决**（仅适合 GPU 大 Batch） |

---

## 3. 零署名合规数据管线、现代蒸馏提纯与 QAT 量化感知微调

> **核心结论**：11.5M 小容量学生模型的质量上限取决于目标分布的条件熵与语料纯净度——通过 **Public Domain / CC0 / 自合成零署名源语料**（`generate_seed_corpus.py` + `prepare_corpus.py` `Q01`–`Q05`）、多句 JSON 批蒸馏、`Q06`–`Q12` 硬清洗与零依赖 **`chrf_mbr`** 重排将多模态译文坍缩为单一高共识目标，再辅以尾段 Per-Channel INT8 QAT，可在商用零署名合规前提下实现几乎零掉点的端侧压缩。

### 3.1 Public Domain / CC0 / 自合成零署名数据策略

- **商用零署名源语料白名单**（通过 `prepare_corpus.py --strict_pd_only` 强制执行，替代旧版 `OPUS-100` 默认主语料路线）：
  1. **US Federal Government works（`17 U.S.C. § 105`）**：SEC EDGAR、Federal Register、USPTO、Caselaw Access Project。
  2. **公有领域开放语料库**：`PleIAs/common_corpus`（硬过滤至 `Public Domain / CC0`）、Harvard `institutional-books-hl`（PD）。
  3. **中国法律与官方文件**：依据《中华人民共和国著作权法》第 5 条（PRC Copyright Law Art. 5）的法律法规及官方文件。
  4. **自合成现代语料**：现代对话（dialogue）、UI 字符串与数值/占位符模板（`generate_seed_corpus.py`）。
- **商用 QA 打分器与评测许可边界**：
  - 商用蒸馏 QA 默认且仅推荐内置零依赖 **`chrf_mbr`**（`--scorer chrf_mbr`）。
  - **`wmt22-cometkiwi-da` 为 `CC-BY-NC-SA`（非商用许可）**：**严禁用于商用训练数据筛选或蒸馏重排**。
  - **`wmt22-comet-da`（`Apache-2.0`）**：**仅限内部离线评测使用**。
- **评测集隔离与去污染**：`FLORES-200` 与 `WMT24++` 严格隔离为内部离线评测集；`prepare_corpus.py` 与 `distill_pipeline.py` 通过 `--decontam_files` 统一执行 **13-word（EN）/ 20-CJK-char（ZH）n-gram 去污染**。

### 3.2 `generate_seed_corpus.py` + `prepare_corpus.py`（`Q01`–`Q05`）实测

- **`generate_seed_corpus.py`**（`--mvp_smoke --workers 4 --split_stress_eval`）：多进程生成 UI、实体、对话、技术四类零署名种子并分离哈希零重叠的压力测试集，实测生成 **`7,500`** 条唯一记录，耗时 **`0.0925s`**（**`81,098.3 rows/s`**），`train_seeds.jsonl` 与 Stress Slices A & C 间 **`0`** 条 SHA-256 重叠。
- **`prepare_corpus.py`**（`Q01`–`Q05`，`--strict_pd_only --workers 4 --decontam_files --report_json`）：执行许可证硬过滤、古英语/OCR 噪声剔除、规范化去重、领域长度分桶与 13-word / 20-CJK-char 去污染，实测保留 **`6,105/6,500`** 条，耗时 **`0.2817s`**（**`23,077.99 rows/s`**）。

### 3.3 现代蒸馏与 `Q06`–`Q12` 提纯流水线图

下图对应 `distill_pipeline.py` 的生产级数据闭环（支持 `--batch_sentences 16` 打包、`--rpm` 限速、`--reasoning_effort low` 控制、`--extra_header` 网关透传、`--check_must_preserve` 实体/数字/占位符多重集守恒、`--decontam_files` 去污染、`--report_json` 审计报告与 `--resume` 增量断点续传）：

```mermaid
flowchart LR
    IN["PD/CC0/自合成清洗语料 (.jsonl / .tsv)"] --> CHK{"--resume 断点检查"}
    CHK -- "已存在 sample_id" --> SKIP["从已有 JSONL 跳过已完成样本"]
    CHK -- "待处理样本" --> PACK["多句打包 (--batch_sentences 16) + RateLimiter RPM 限速 + ThreadPoolExecutor 并发"]

    PACK --> API["OpenAI 兼容教师 API (--reasoning_effort low / extra_header / 指数退避重试)"]
    API --> PARSE{"_extract_json_array 解析与长度对齐校验"}
    PARSE -- "对齐成功" --> UNPACK["解包每句 N 条原始候选"]
    PARSE -- "解析/长度失败" --> FB["自动降级: 单句回退请求 generate()"]
    FB --> UNPACK

    UNPACK --> CLEAN["Q06-Q12 清洗: 去套话前缀 → 空/纯标点 → 原文照抄 → 字符密度感知长度比(CJK 2.5×) → N-gram 复读 → --check_must_preserve 实体/数字/占位符守恒"]
    CLEAN --> RERANK["商用安全重排: --scorer chrf_mbr (零依赖; 禁用 CC-BY-NC-SA wmt22-cometkiwi-da)"]
    RERANK --> GATE{"best.score ≥ min_score & 通过去污染?"}

    GATE -- "通过" --> KEEP["保留最高共识单一译文"]
    GATE -- "丢弃" --> DROP["标记 tgt=null 并记录 rejected_reasons"]

    KEEP --> FLUSH["线程安全增量写入 --output_jsonl (write_lock + flush 断点续传)"]
    DROP --> FLUSH
    SKIP --> MERGE["按原始顺序聚合记录"]
    FLUSH --> MERGE
    MERGE --> TSV["导出平行训练语料 --output_tsv + --report_json 审计报告"]
```

### 3.4 启发式过滤、`Q12` 守恒与 MBR 重排的关键细节

- **脚本感知有效长度比**：中英等 Latin↔CJK 语对的字符数天然不对称，`HeuristicFilter` 将每个 CJK 字符折算为 `2.5×` 拉丁字符信息密度（`eff_len = non_cjk + 2.5 * cjk`），在 `[0.35, 2.8]` 区间内精准剔除漏译与幻觉扩写。
- **`Q12` 多重集守恒与去污染**：启用 `--check_must_preserve` 后，校验占位符、URL、货币符号与数字在源/译文之间的多重集一致；启用 `--decontam_files` 后，过滤任何命中评测集 13-word（EN）/ 20-CJK-char（ZH）n-gram 的样本，并通过 `--report_json` 持久化 `Q06`–`Q12` 审计指标。
- **商用零依赖 `chrf_mbr` 共识重排**：默认内置零依赖字符 6-gram `ChrFMBRReranker`（$U(h_i) = \frac{1}{N-1}\sum_{j \ne i}\text{chrF}(h_i, h_j)$），可在无 GPU 且完全商用零署名合规的环境下完成共识提纯。切勿在商用蒸馏管线中使用 `wmt22-cometkiwi-da`（`CC-BY-NC-SA` 非商用）。

### 3.5 QAT（量化感知微调）策略与导出对齐

窄宽度模型（`d_model=256`）的 SwiGLU 门控通道容易产生激活离群值，纯离线 PTQ 常造成 `0.5–1.5` COMET 掉点。Pan 在 `model.py` 与 `train.py` 中采用 **BF16/FP16 全量收敛 → 最后 10–15% 步数开启 QAT 尾段微调** 的两阶段策略：

- **权重伪量化（`QATLinear` + STE）**：调用 `model.enable_qat(True)` 后，所有 `nn.Linear` 原地替换为 `QATLinear`（严格保持 `state_dict` 键名不变，且通过对象引用断言 `lm_head.weight is embed.weight` 确保词表共享不被破坏），前向执行 Per-Output-Channel 对称 INT8 伪量化（量化网格 `[-127, 127]`，`scale = max(|W_row|) / 127.0`），反向采用直通估计器（STE）。
- **激活与敏感算子保护**：新模型按 token 的最后一维独立计算动态 quint8 范围，保留零点和 STE；旧检查点沿用整张量范围。PyTorch Dynamic INT8 仍按对应后端量化，不等同于训练时逐 token 伪量化。编码器逐层清零填充位置。RMSNorm 归约、RoPE、SSRU 门控和递归状态、交叉熵及 CTC log-softmax 使用 FP32。
- **SSRU**：候选更新为 `u / sqrt(1 + mean(u²))`，逐 token 计算；每层的递归、交叉注意力和 FFN 三个残差分支均乘 `1/sqrt(3 × dec_layers)`，不缩放缓存状态。编码器仍按 `1/sqrt(2 × enc_layers)` 缩放。
- **温度和绑定词表**：QK 归一化后仅对 Q 乘每头可学习增益（初始 1，限制在 `[0.25, 4]`），兼容缓存 K/V。输出投影对已经归一化的隐藏态使用 `γ × E[i] / ‖E[i]‖₂`，零行分母取 1。词表参数仍共享，初始化标准差仍为 0.02；短名单折叠行系数，CTC 反馈仍取原始输入向量。两类温度都不做权重衰减。标准 10+1 层、8 头非共享 SSRU 新增 89 个标量，不改变 MiB 级体积估算。
- **学习率**：编码器、解码器和共享词表各有倍率，按倍率和是否衰减分组。可选 WSD 在预热和末段余弦衰减间保持峰值，按成功更新次数推进；三条主训练脚本（`429k` / `v2.1` / `v3`）默认保留最后 40% 用于衰减，解码器使用半速。
- **分阶段 QAT、Z-loss 与健康闸门**：可选 `--qat_act_start_ratio` 支持单次训练内从 Weight-only QAT 平滑过渡到 Weight+Activation QAT（断点续训保留过渡步与激活量化状态）；可选 `--z_loss_weight`（默认 `0.0`）按有效 token 计算 FP32 logit Z-loss（验证集保持纯 NLL/CE/CTC，不影响评测口径）；可选 `--health_gate_*`（默认关闭）在连续异常或超过硬上限时将 `health_state` / 批次诊断写入 `failure_forensics.pt` 并中止。
- **算子融合与快路径（`model.py` / `train.py` / `ada_ssru_smem.py`）**：PyTorch ≥2.4 下 `RMSNorm`、`normalize_qk` 与 `bound_ssru_update` 自动路由至融合 `F.rms_norm`（保留 FP32 归约与低版本回退）；FP32 路径跳过冗余 `.float()/.to()`，`t_q=1` 省去 Q/输出 transpose，`SSRU` 单步使用 `torch.lerp`；训练期多步 `SSRU` 在 CUDA+Triton 下使用单融合前后向 linear-scan 内核，在 CPU/无 Triton 下回退至向量化 Hillis-Steele 并行前缀扫描（CPU `B=16, T=192` 前后向实测 **`10.0×` 加速**：`1,634 ms → 163.4 ms`）；`train.py` 提供可选 `--compile` / `--compile_mode`。
- **分模块参数统计**：`count_component_parameters()` 与 `estimate_model_size()` 按对象引用去重拆分 `N_emb` / `N_enc` / `N_dec`，并在训练启动时打印各自占比，便于 `D/N` 与压缩比实验对账。
- **Shortlist 同步量化验证**：在 `translate_ssru_greedy` 与 `shortlist_and_quant.py` 中，被裁剪出的 `[K, 256]` Shortlist 权重子集同样经过逐行对称 INT8 量化，确保训练期假量化、PyTorch 验证与 Phase 4 原生 SIMD 内核之间的数值余弦相似度 `> 0.999`。

---

## 4. 教师模型选型与 Colab 算力配比

> **核心结论**：百万级蒸馏的核心约束是「单位百万译文成本 × 吞吐速度 × 多语言质量」的乘积；商业 API 批量蒸馏首选 **`GLM-5.3-Flash`（务必开启 `reasoning_effort=low`）**，本地私有部署首选 **Apache 2.0 的 `Gemma 4 12B/26B`**，而重推理/高价编码旗舰模型不应投入全量语料合成。

### 4.1 教师模型选型工程对比表

| 候选教师模型 | 许可与架构特征 | 翻译质量与风格 | 吞吐与成本特征 | Pan 蒸馏推荐定位与工程注意项 |
| :--- | :--- | :--- | :--- | :--- |
| **`GLM-5.3-Flash`** *(API 首选)* | **MIT** 开源许可；`320B` 总参 / `18B` 激活 MoE | 中英及多语言流畅度极高，指令遵循稳健，JSON 批格式解析成功率高 | **极低单价 + 高并发吞吐**；为 `distill_pipeline.py` 默认模型 | **百万级 API 批蒸馏主力**；必须显式传 `--reasoning_effort low`（或关闭思考），避免思考 token 吞噬延迟与预算 |
| **`Gemma 4 12B / 26B`** *(本地首选)* | **Apache 2.0** 开源权重；稠密 / 轻量高效结构 | 多语言覆盖均衡、术语干净、几乎无多余套话前缀 | 零外部 API 费用；单张 L4/A100 上 vLLM 批吞吐极高 | **本地 vLLM 自建教师主力**；适合数据合规敏感语料、离线大规模自生成或 Colab L4/A100 长期跑批 |
| **`Qwen / DeepSeek` 系列** *(如 Qwen2.5/3 32B–72B, DeepSeek-V3)* | Apache 2.0 / MIT 开源生态 | **中英（Zh↔En）及中日/CJK 语对表现顶尖**，专业领域术语准确 | 32B–72B 需 A100 或多卡 FP8/AWQ；API 价格适中 | **中英高质量补强 / 多教师集成（Ensemble）来源**；若选用带思考链的推理变体，需严格限制思考预算 |
| **`Grok 4.7`** *(不推荐)* | 闭源长程推理导向模型 | 偏向长程推理与解释性输出，**较话痨（易附带解释/注释）** | 生成慢、**无原生 Batch API**、单句清洗丢弃/截断成本高 | **不用于大批量蒸馏**；高延迟与无批处理接口导致百万句周期与成本均失控 |
| **`GPT-6.3 Astra`** *(仅作黄金标尺)* | 闭源编码与复杂推理旗舰 | 顶级语义理解，但面向软件工程/长推理而非高频短句翻译 | **输出约 \$40 / 1M tokens**，较 `GLM-5.3-Flash` 贵两个数量级 | **严禁用于全量蒸馏**；仅限抽取 `1k–5k` 难句作为人工/自动评测的黄金校准集（Golden Audit Set） |

### 4.2 Colab GPU 算力分工矩阵（免费 T4 / L4 / A100）

在 Colab 有限的会话时长与显存配额下，应将「API 批蒸馏（网络 I/O 密集）」「本地 vLLM 教师（大显存密集）」与「学生训练（计算密集）」严格解耦：

| Colab 规格 | 硬件特性 | API 批蒸馏（`distill_pipeline.py`） | 本地 vLLM 教师部署 | 学生训练与 QAT（`train.py`） |
| :--- | :--- | :--- | :--- | :--- |
| **免费 T4（16 GB）** | Turing 架构；仅支持 `FP16`（无原生 `BF16`），显存带宽 ~320 GB/s | **强烈推荐**：几乎不占显存；开启 `--batch_sentences 16 --reasoning_effort low --scorer chrf_mbr --check_must_preserve --resume` | **不推荐**：16 GB 仅勉强塞下 7B–12B INT4/AWQ，KV Cache 极小、批吞吐低 | **适合 PoC 与单语对轻量实验**：Pan 仅 ~11.5M 参数，开启 `--fp16` + 长度分桶 + `batch_size=128–256` 可流畅训练 |
| **L4（24 GB）** | Ada Lovelace 架构；**原生 `BF16` + FP8**，能效比极高 | **商用零依赖 `chrf_mbr`**：纯 API 批蒸馏无需挂载非商用 QE 模型（**禁用 `wmt22-cometkiwi-da` `CC-BY-NC-SA`**） | **高性价比甜蜜点**：可流畅运行 **`Gemma 4 12B`（BF16/FP8）** 或 **`Gemma 4 26B`（FP8/AWQ）**，配合本地 `127.0.0.1:8000/v1` 零费用跑批 | **Phase 2–3 主力训练卡**：原生 `--bf16` + `batch_size=256–512`，数小时内完成 2M–5M 语料收敛与尾段 QAT 微调 |
| **A100（80 GB）** | Ampere 架构；原生 `BF16`、HBM2e 2 TB/s 超高带宽 | **仅用于离线评测**：适合对隔离评测集执行 `wmt22-comet-da`（`Apache-2.0`）大 Batch 离线评测 | **满血本地教师引擎**：无压力托管 **`Gemma 4 26B`（BF16）**、`Qwen 32B–72B`（FP8/AWQ），vLLM 大并发吞吐拉满且零 RPM 限制 | **Phase 2 A/B 矩阵与多语对批量冲刺**：快速并行对比 `ssru` / `ctc` / `ctc_refine` × `V=16k/32k`，以及 6 组多语对规模化量产 |

### 4.3 推荐实操工作流

1. **零成本/低预算启动（T4 + `GLM-5.3-Flash` API）**：先运行 `generate_seed_corpus.py --mvp_smoke --workers 4 --split_stress_eval` 与 `prepare_corpus.py --strict_pd_only --workers 4 --decontam_files ...`，再在免费 T4 实例上运行 `distill_pipeline.py --model glm-5.3-flash --reasoning_effort low --batch_sentences 16 --scorer chrf_mbr --check_must_preserve --output_jsonl ckpt.jsonl --resume` 增量落盘；完成后原地用 T4 跑 `train.py --fp16` 验证 `1L-SSRU` 与 `1-Step CTC` 基线。
2. **中规模量产（L4 + 本地 `Gemma 4` / `GLM-5.3-Flash` + `chrf_mbr`）**：在 L4 上用 vLLM 托管 `Gemma 4 12B/26B`（或结合 `GLM-5.3-Flash` 做双教师候选池），继续使用商用零依赖 `--scorer chrf_mbr` + `--check_must_preserve` 产出高纯度语料，再直接切换 L4 `--bf16` 完成完整训练与 QAT 定型。离线质量验收使用隔离的 `FLORES-200` / `WMT24++` 与 `wmt22-comet-da`（`Apache-2.0`）。

---

## 5. 词表规模选型与实测基准（Vocabulary Sizing & CPU INT8 Benchmark）

> **核心结论**：在端侧 20 MB 体积上限、Colab T4 显存与中低资源蒸馏语料稀疏度三重约束下，**Phase 2 A/B 淘汰赛锁定 `16k` 词表**，**生产部署甜蜜点为 `16k–32k`**。引入句级词法 Shortlist（`k=256`，强制包含 `blank_id=0`）后，`2-Step CTC-Refine` 的双步 `lm_head` 开销可压降约 **10×–18×**，使 `32k`（`15.76 MB`、`7.45 ms/sent`）成为延迟与体积的帕累托最优工作点。

### 5.1 基准测试环境与配置

- **硬件与运行时**：Intel Xeon Platinum 8481C（`2` 逻辑核，`threads=2`）、PyTorch `2.15.0+cpu`、动态 INT8（对 `nn.Linear` 执行 `quantize_dynamic`）。
- **模型拓扑**：`10L Enc + 1L Dec`（`ctc_refine` 额外包含 `1L Refine`），`d_model=256, n_heads=8, d_ff=512, ctc_upsample=2`。
- **评测口径**：`batch=1`，`10` 次 Warmup + `40` 次计时；按词表 Fertility 折算单句长度（`16k: 24`、`32k: 21`、`64k: 19`、`128k: 18`）。

### 5.2 Fertility 折算单句延迟与模型体积实测表

| 词表规模 (句长) | INT8 体积 (`ssru`/`ctc`) | `ctc_refine` 体积 / 备注 | INT4-Embed 理论体积 | `SSRU (k=128)` | `1-Step CTC (Full)` | `2-Step CTC-Refine (Full)` | `2-Step CTC-Refine (Shortlist k=256)` |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **`16k` (24)** | `11.01 MB` | `11.76 MB` | `9.01 MB` | `13.75 ms` | `7.71 ms` | `9.54 ms` (`lm1+2=2.51 ms`) | **`7.74 ms`** (`lm1+2=0.26 ms`, `129.2 sent/s`) |
| **`32k` (21)** | `15.01 MB` | `15.76 MB` | `11.01 MB` | `12.15 ms` | `8.34 ms` | `11.17 ms` (`lm1+2=4.31 ms`) | **`7.45 ms`** (`lm1+2=0.24 ms`, `134.3 sent/s`) |
| **`64k` (19)** | `23.01 MB` | `23.76 MB`（突破 20 MB 上限） | `15.01 MB` | `11.77 ms` | `10.32 ms` | `14.72 ms` (`lm1+2=7.80 ms`) | **`7.19 ms`** (`lm1+2=0.23 ms`) |
| **`128k` (18)** | `39.01 MB` | `39.76 MB`（Embedding 占 82%） | — | `11.68 ms` | `17.58 ms` | `24.88 ms` (`lm1+2=17.20 ms`) | **`7.06 ms`** (`lm1+2=0.22 ms`) |

### 5.3 关键工程结论与训练端约束

1. **全词表 `lm_head` 的 L2/L3 缓存悬崖**：未启用 Shortlist 时，`ctc` 与 `ctc_refine` 在大词表下会触发严重的 L2/L3 缓存抖动。在 `128k` 词表、固定长度 `24→48` 条件下，`1-Step CTC` 延迟飙升至 `36.50 ms`，`2-Step CTC-Refine` 飙升至 `54.96 ms`（其中 `lm1+2=42.55 ms`），缓存驱逐甚至拖慢了 Encoder 本身（从 `5.5 ms` 退化至 `10.41 ms`）。
2. **句级词法 Shortlist 彻底解除输出层瓶颈**：为 `ctc` 与 `ctc_refine` 启用句级词法 Shortlist（`k=256`，并强制纳入 `blank_id=0`）后，`2-Step CTC-Refine` 的双步 `lm1+2` 耗时降低约 **10×–18×**（`16k` 下由 `2.51 ms` 降至 `0.26 ms`；`32k` 下由 `4.31 ms` 降至 `0.24 ms`），使 `32k`（`15.76 MB`、`7.45 ms/sent`）成为端侧综合帕累托甜蜜点。
3. **训练端显存与语料稀疏度约束**：
   - **Colab 16 GB T4 显存预算**：`ctc_refine` 训练需同时驻留双步 FP32 Logits、`log_softmax` 与梯度，在 `Batch=32, T_src=64` 下仅输出层激活与梯度即占用：`16k = 1.25 GB`、`32k = 2.50 GB`、`64k = 5.00 GB`、`128k = 10.00 GB`、`256k = 20.00 GB`（直接 OOM）。
   - **Zipf 长尾稀疏性**：在 `100k–3M` 句级蒸馏语料规模下，`64k+` 词表会产生大量训练不充分的长尾 Token，损害窄宽度模型的嵌入质量。
4. **最终选型决策**：**Phase 2 A/B 淘汰赛锁定 `16k` 词表**；生产部署甜蜜点为 **`16k–32k`**。除非语料规模扩展至 **50M+ 双语/多语言语料** 并配套 **INT4-Embed** 压缩，否则**不要使用 `64k / 128k / 256k`** 词表。

### 5.4 本地 CPU PoC 工程验证与决策（PoC 1–3）

以下三项工程决策均来自本地 CPU PoC 实测（含 1,500 步高收敛验证），作为 Phase 2 训练与部署默认配置：

1. **Shortlist `k` 拐点（`poc_shortlist_curve.py`）**：`k=128` 时 OOV 高达 `7.58%–8.77%`；推荐默认 **`k=512`**（`16k` 召回 `97.71%`、端到端 `10.06 ms/sent` / `1.25×`；`32k` 召回 `96.44%`、端到端 `9.51 ms/sent` / `1.41×`，查表开销仅 `0.093–0.097 ms/sent`），`32k` 可视情况放宽到 `512–1024`（`9.86 ms/sent`）。
2. **Step 2 反馈机制（`poc_refine_feedback.py` & `poc_refine_feedback_long.py`）**：采用 **`B-det`（`ctc_refine_topk=4` 软概率加权 + `logits1.detach()`）**。
   - 早期短程验证（`poc_refine_feedback.py`）：对比硬 `argmax` 基线，验证集 L2 CTC Loss 从 `1.2655` 降至 `1.2247`、`1-WER` `65.90% → 66.63%`、相邻重复词率下降 `31%`（`0.869% → 0.600%`）、长度 MAE `0.417 → 0.275`，满血 INT8 仅增加 `+0.104 ms/sent`（`0` 新增参数）。
   - **1,500 步高收敛反馈对比（`poc_refine_feedback_long.py`）**：`B-det`（Top-4 软反馈 + `detach`）在余弦退火后断层胜出，验证集 Exact Match 达 **`53.25%`**（比硬 `argmax` `A` `37.25%` 高 **`+16.00 pp`**，比置信度门控 `C` `43.75%` 高 **`+9.50 pp`**），`1 - WER` 达 **`95.72%`**（`+2.50 pp` vs `A` / `+2.67 pp` vs `C`），L2 CTC 降至 **`0.1850`**（vs `0.2512` / `0.2507`）。
3. **INT8 量化策略（`poc_qat_gap.py` & `poc_qat_gap_long.py`）**：
   - 早期短程（`poc_qat_gap.py`）因权重与激活尚未放大，纯 FP32 + PTQ 仅掉 `-0.10 pp` `1-WER`（`S2 Top-1` 一致率 `99.19%`），但纯权重 QAT 未覆盖激活漂移。
   - **1,500 步高收敛量化对比（`poc_qat_gap_long.py`）**：随收敛推进，权重 `Max|W|` 翻倍（`2.00×`）、线性输入激活峰值增长 `1.48×–1.97×`（`encoder_layers` `Peak/RMS` 达 `99.43×`），全词表 PTQ Dynamic INT8 出现 **`-2.25 pp`** Exact Match 掉分（`53.25% → 51.00%`）；在最后 **15% 低 LR 尾巴（`--qat --qat_start_ratio 0.85`）** 开启 **权重 per-channel + 激活 per-tensor `quint8` STE QAT** 后，全词表 INT8 升至 `52.50%` EM（`+1.50 pp` vs PTQ）、Shortlist INT8 升至 **`59.00%` EM / `96.40%` `1-WER` / `99.73%` `S2 Top-1`**（比 PTQ 与纯 FP32 基线均高 `+1.50 pp`）。
   - **最终 Phase 2 量化建议**：默认启用 **`--qat --qat_start_ratio 0.85`**（末段 15% 低 LR 权重+激活 STE QAT）+ `unwrap_qat()` 导出 Dynamic INT8 + `k=512` Shortlist。
   - **生产代码演进（当前 `main`）**：在历史 `poc_qat_gap_long.py` per-tensor 验证基础上，`model.py` / `train.py` 已将新模型默认激活伪量化升级为 **逐 token 动态 `quint8`（`--qat_per_token`）**，支持 `--qat_act_start_ratio` 实现单次训练内 Weight-only → Weight+Activation 分阶段切换；三条主训练脚本（`429k` / `v2.1` / `v3`）将延迟 QAT 起点设为 `0.90`。
4. **3,000 步三路锦标赛与 Step-2 Loss 权重预热（`poc_tournament_3k_*.py` & `poc_refine_fix_*.py`）**：
   - 在 12,000 句训练 / 500 句验证、3,000 步、末段 15% W+A STE QAT 的严格对照下，单线程 CPU `batch=1` 动态 INT8 + Shortlist 实测：`1L-SSRU` 达 `100.00%` EM（`5.35 ms/句`、`2,244 tok/s`）；`1-Step CTC` 达 `99.20%` EM（`2.02 ms/句`、`5,934 tok/s`，**2.65×** 加速）；未加预热的 `2-Step CTC-Refine` 基线（`w_ref=1.0`）仅达 `95.20%` EM（Step 500 仅 `12.00%`），原因在于训练初期 Step-2 噪声梯度经 `h1` 全额反传拖慢了 Step-1 对齐。
   - **修复对照**：硬截断 `h1.detach()` 虽缓解初期拖拽（Step 500 `17.40%`），但切断了中后期 Step-2 对共享 Encoder 的协同监督，Full Vocab QAT-INT8 停在 `89.40%`（Shortlist `98.60%`）；而**保持 `h1` 不断梯度 + 前 30% 将 `refine_loss_weight` 从 `0 → 0.5` 线性预热**（`--refine_loss_weight 0.5 --refine_loss_warmup_ratio 0.30`）在 Step 500 即跳升至 `34.60%`（`+22.60 pp`），Step 3,000 达到 **Full Vocab QAT-INT8 `100.00%` EM / Shortlist QAT-INT8 `99.80%` EM**（FP32 与 PTQ+SL 均为 `100.00%`，`L1=0.0003`、`AdjRep=0.000%`），在保持 `2.65 ms/句`（`4,522 tok/s`，**2.02×** 快于 `1L-SSRU`）的同时全面反超 `1-Step CTC` 并追平自回归质量。

### 5.5 目标部署端矩阵：端侧 CPU L2/L3 vs CUDA GPU（Triton SMEM）

Pan 区分端侧 CPU 与通用 CUDA GPU 两类推理形态，共享同一训练权重但采用不同的推理图策略：

| 部署形态 | 目标硬件与缓存预算 | 量化与词表策略 | 推理图与批处理策略 |
| :--- | :--- | :--- | :--- |
| **端侧即时翻译（Edge）** | 通用 CPU（单核 L2 `1–2 MiB` / L3 `16–36 MiB`，含 13/14 代酷睿共享 LLC） | INT8 权重 + `k=512` 句级 Shortlist（Decoder `0.75 MB` + Shortlist `128 KB` 完整驻留单核 L2） | **`batch=1` 单核绑定**（避免 OpenMP 同步开销）；可选 CTC-Draft + `1L-SSRU` 投机并行验证（`t=4/8` 小 GEMM 提速 `1.92×–2.55×`） |
| **CUDA GPU 加速解码** | 支持 Triton 的 CUDA GPU | 浮点 FP16 解码权重，支持 `k=512` Shortlist 或全词表 `16k` | `ada_ssru_smem.py` 整行 Triton SMEM 融合 `1L-SSRU`（支持 `soft_bound`/`res_scale`）+ `B=1` 向量 GEMV 核 + 分桶 FP16 编码图 + 硬件 `cudaAccessPolicyWindow` L2 持久化钉扎 + CUDA Graph 回放（单句评测入口：`eval.py --fast_decode`，基准：`bench_ada_smem.py`） |

- **扩大版压力测试结论（`poc_scaleup_*.py`，`V=1,024`, 25k/1k, 45% 主从句倒装）**：在长句强重排语对（如 En↔Zh）上，`1L-SSRU` 以 **`95.38%` 1-WER / `34.3%` EM** 断层领先 `1-Step CTC`（`58.72%`）与 `2-Step CTC-Refine`（`Shared 6L` `58.61%`），确立 `1L-SSRU` 为 En↔Zh 绝对生产主力；同时 `--share_enc_layers` 不仅压缩 `33.2%` 参数，还在有限步数下带来 `+15.65 pp` 正则化收益。

### 5.6 词表瘦身与 FFN 扩容：`V=12,288` 干净词表 + `d_ff=768`（`v3` 实测）

为释放嵌入层占比给 `SwiGLU FFN`，`v3` 配方（[scripts/build_spm_and_shortlist_12k.sh](../scripts/build_spm_and_shortlist_12k.sh) + [scripts/train_v3_12k_dff768.sh](../scripts/train_v3_12k_dff768.sh)）将词表从 `16,384` 收敛至 **`12,288`** 并将 `d_ff` 提升至 **`768`**（`NMTConfig` 默认值仍保持 `16384/512` 向后兼容）：

**当前预构建版（20,000 对口语增补）**：重训后的 12k 词表含 2,982 个单字汉字、3,509 个多字词元；`ascii_len_gt_12` 为 0，`ascii_extra_variants` 为 894，`cjk_3plus` / `cjk_4plus` 为 416 / 89，`cjk_dummy_prefix` / `multi_punct_combos` 为 66 / 38。短名单覆盖率按候选并集计算，不截断到 512。

| 留出评测集 | EN 平均 token | ZH 平均 token | ZH BF% | Shortlist TokCov | 平均候选数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `valid_balanced_clean.tsv` | 33.86 | 28.81 | 0.986% | 89.90% | 603.7 |
| `eval_slice_a_ui.tsv` | 9.05 | 9.59 | 0.000% | 98.05% | 433.2 |
| `eval_slice_b_hard_long.tsv` | 121.57 | 96.45 | 0.823% | 92.25% | 993.3 |
| `eval_slice_c_entities.tsv` | 57.10 | 58.02 | 2.078% | 94.87% | 610.1 |

**历史对照（6,947 对口语增补）**：以下超参取舍及两张对比表使用上一版 12k 词表和短名单。
- **关键超参取舍**：
  - 不选 `V=8,192`：扣除 `256` byte-fallback 与 `~3,090` 常用单字汉字后，仅余 `~4.8k` 槽位，会过度切碎中文多字词并显著推高自回归步数。
  - `--character_coverage 0.9995`（而非 `0.999`）：实测 `0.999` 会丢失 `Σ / Δ / 【 / 】 / ≤ / θ / 纺 / 浦 / 遂` 等常见字/符号，使 `valid_balanced_clean.tsv` 中文 byte-fallback 从 `0.764%` 飙升至 `1.422%`；保持 `0.9995` 可在 `pan-v7-nextgen` 自然句上保留 `2,988` 个单字汉字并把 ZH BF% 控制在 **`0.992%`**（`<1.0%`）。
  - `--max_sentencepiece_length 12`（而非 `8`）：避免切碎 `pan_16k_v2` 中约 `2,000` 个长度为 `9–12` 的高频英文词。
  - 仅使用 `pan-v7-nextgen` 纯自然句（`data/train_v2_stage2_natural.tsv`，540k 行）并开启 `--clean_vocab_noise`（清理零宽/控制符与重复标点长串）。

| 审计指标 (`train_spm.py --audit_vocab`) | `pan_16k_v2` | `pan_12k_v3` | 变化 |
| :--- | ---: | ---: | ---: |
| `total_pieces` | 16,384 | 12,288 | -25.0% |
| `ascii_len_gt_12` | 96 | **0** | -100% |
| `ascii_extra_variants` | 1,392 | 883 | -36.6% |
| `cjk_1char` / `cjk_multi` | 3,110 / 5,275 | **2,988** / 3,496 | -122 / -33.7% |
| `cjk_3plus` / `cjk_4plus` | 1,050 / 352 | 420 / 90 | -60.0% / -74.4% |
| `cjk_dummy_prefix` / `multi_punct_combos` | 129 / 56 | 65 / 37 | -49.6% / -33.9% |

| 留出评测集 | EN tok (`16k→12k` / Δ%) | ZH tok (`16k→12k` / Δ%) | ZH BF% (`16k→12k`) | Shortlist TokCov (`16k→12k`) | Avg `\|S\|` (`16k→12k`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `valid_balanced_clean.tsv` | 30.55 → 33.80 (+10.67%) | 26.05 → 28.79 (+10.52%) | 0.764% → 0.992% | 90.83% → 89.79% | 628.9 → 602.8 |
| `eval_slice_a_ui.tsv` | 8.60 → 9.17 (+6.72%) | 9.34 → 9.59 (+2.69%) | 0.000% → 0.000% | 98.91% → 97.78% | 454.2 → 433.0 |
| `eval_slice_b_hard_long.tsv` | 114.43 → 121.58 (+6.26%) | 91.63 → 96.25 (+5.04%) | 0.609% → 0.819% | 92.05% → **92.30%** | 1088.9 → 989.5 |
| `eval_slice_c_entities.tsv` | 50.39 → 56.95 (+13.02%) | 51.83 → 58.08 (+12.06%) | 0.150% → 2.077% | 97.96% → 94.65% | 552.3 → 609.7 |

> `pan-v7-nextgen` 基于 `clean-v6.1` 全量源池叠加 `W3`、`colloquial_en_zh`、8 类 `synthetic_en_zh` 及 `bible_en_zh_clean` 后，已删除的 v5 机械 DevOps/SKU 模板词（`▁在灰度节点池`、`▁在预发环境`、`映射为可`、`▁SKU`、`令牌桶限流器` 等）仍保持清零（仅 `://` 与 `▁{{` 来自合法的 `format`/`ui` 示例句）。真实长句 `eval_slice_b_hard_long.tsv` 的 Shortlist 覆盖率达 `92.30%`（高于 `16k` 的 `92.05%`），`valid_balanced_clean.tsv` ZH BF% 为 `0.992%`。
