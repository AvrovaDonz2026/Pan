# Pan 研发路线图（Roadmap）

> **文档版本**：v2.3（2027-01-01）｜**适用仓库**：`AvrovaDonz2026/pan`  
> 本文档定义 Pan 从 CPU 架构验证、**Public Domain / CC0 / 自合成零署名语料管线** 到原生 SIMD 推理引擎落地的四个演进阶段。每个阶段均设有**硬性定量验收闸门（Exit Criteria）**——覆盖隔离离线评测质量（`FLORES-200` / `WMT24++` `wmt22-comet-da` / chrF++）、INT8 体积红线与 4 核 CPU `batch=1` P50/P95 延迟——未达标不得进入下一阶段。

---

## 阶段演进总览

```mermaid
flowchart LR
    P1["Phase 1: CPU 架构与零署名语料管线 PoC (已完成核心骨架)"] --> G1{"Gate 1: 零 NaN 收敛 / INT8 ≤14 MB"}
    G1 --> P2["Phase 2: PD/CC0 百万级蒸馏与 A/B 淘汰赛 (SSRU vs CTC vs Refine)"]
    P2 --> G2{"Gate 2: FLORES-200 COMET +1.5 / 选定主力拓扑"}
    G2 --> P3["Phase 3: QAT INT8/INT4 定型与多语对量产 (Shortlist 调优)"]
    P3 --> G3{"Gate 3: QAT ΔCOMET <0.2 / 整包 10–20 MB"}
    G3 --> P4["Phase 4: .pan 二进制导出与纯 Go / C++ / WASM SIMD 引擎"]
    P4 --> G4{"Gate 4: 4 核 batch=1 >1,000 tok/s (P50 <24 ms) / ΔCOMET <0.05"}
```

---

## Phase 1：CPU 架构、零署名数据管线与收敛 PoC（当前阶段）

**核心目标**：在不依赖大规模算力的前提下，跑通深瘦编码器 + 三分支解码器 + Public Domain / CC0 零署名数据管线的完整代码闭环，验证梯度稳定性、合成重排收敛性与端侧体积/延迟数量级。

### 关键交付物
- [x] **单文件零依赖 PoC（`deep_thin_nmt_poc.py`）**：完成 Pre-RMSNorm + RoPE + SwiGLU + DeepNorm 10L 编码器，支持 `1L-SSRU` 与 `1-Step CTC` 一键对比。
- [x] **零署名语料生成与 `Q01`–`Q05` 清洗管线**：完成 `generate_seed_corpus.py`（`--mvp_smoke --workers 4 --split_stress_eval` 实测 `7,500` 唯一行、`0.0925s` / `81,098.3 rows/s`，`train_seeds.jsonl` 与 Stress Slices A & C 间 `0` SHA-256 重叠）与 `prepare_corpus.py`（`Q01`–`Q05`、`--strict_pd_only --workers 4 --decontam_files --report_json` 实测保留 `6,105/6,500` 条、`0.2817s` / `23,077.99 rows/s`）。
- [x] **模块化生产骨架**：完成 `model.py`（含 `ssru`/`ctc`/`ctc_refine`、`share_enc_layers`、Per-Channel STE `QATLinear`）、`train.py`、`distill_pipeline.py`（多句 JSON 批蒸馏 `--batch_sentences 16 --reasoning_effort low` + `Q06`–`Q12` 校验 `--check_must_preserve --decontam_files --report_json` + 商用零依赖 `--scorer chrf_mbr` + JSONL 断点续传）与 `shortlist_and_quant.py`。
- [x] **训练稳定性加固与 CPU 回归测试（`c08b9f7` / `2c4a84d` / `3621c41`）**：落地 FP32 `SSRU`/RoPE/CE、SSRU 平滑上界与解码器残差缩放、归一化 Tied Head 与可学习 QK 增益、深度缩放输出初始化（`--depth_scaled_init`）、共享编码器独立每层 `RMSNorm`（`--unshared_enc_norms`）、逐 token 与分阶段 QAT（`--qat_act_start_ratio`）、WSD 调度与分模块 LR 倍率、`--max_tokens` 动态分批、可选 FP32 Z-loss（`--z_loss_weight`）、早停健康闸门（`--health_gate_*`）、`N_emb`/`N_enc`/`N_dec` 参数拆分与 `failure_forensics.pt` 诊断落盘。
- [x] **核心算子融合与仓库清理（`ae0fe4c` / `e04dfec`）**：`F.rms_norm` 融合、CUDA Triton / CPU Hillis-Steele 并行 SSRU 扫描（CPU `B=16, T=192` 前后向 **`10.0×` 加速**）、`--compile`、`B=1` 向量 GEMV 与分桶 FP16 编码 CUDA Graph，清理未使用的 B580 / TRT 导出脚本。
- [x] **干净 `V=12,288` 词表 + `d_ff=768`（`v3`）配方（`729c3c3`）**：升级 `train_spm.py` 清洗与 `--audit_vocab`、构建 `pan_12k_v3`（`character_coverage=0.9995, max_sentencepiece_length=12`）与 `shortlist_k512_12k_v3.json`（`1,604.2 KB`）、新增 `scripts/train_v3_12k_dff768.sh`（`12.66M / 12.07 MiB` INT8，11 层 SwiGLU FFN `+50%`）、参数化 `bench_gpu_l2.py`；**34 项 CPU 回归测试全部通过**（`tests/test_training_stability.py` / `test_paired_stage2.py` / `test_train_spm.py`）。
- [x] **`pan-clean-v6.1` 源池清洗、配比重建与词表重训（`d10d38f`）**：完成 `pd_balanced_100k` / `train_97k_cleaned` / `w2` / `w3` / `colloquial_en_zh` 修复与隔离（11 源池 `489,247 → 488,459` 行，主池 `473,057` + 可选 W3 `15,402`；口语包补齐 273 条句末标点）；修复 `build_stage2_mix.py` `--w3`/`--colloquial` 集合耦合，重建 Stage 1/2 与 `data/mix/stage2.tsv` 并重训 `pan_12k_v3.*`。
- [x] **`pan-v7-nextgen` 全量均衡扩容数据集（`560k / 540k`，含 20k 口语）与词表/短名单重训**：整合 `clean-v6.1` 全源池、`W3`、`colloquial_en_zh`（扩展至 `20,000` 对）、8 类 `synthetic_en_zh`（`172,208`，保护性繁简修复 39 处）及 `bible_en_zh_clean`（`2,508`），合计 `659,650` 对唯一干净自然句与 `18,358` 对多义词典锚点；构建 Stage 1（`560,000` 行，`520,298` 去重，`92.9%` 唯一）与 Stage 2 / `data/mix/stage2.tsv`（`540,000` 行，`515,068` 去重，`95.4%` 唯一，最高过采样 `1.402×`，`colloquial_v2` `1.000×`，5 大域目标 token 占比 `15.23%–23.13%`），重训 `pan_12k_v3.*`（`2,982` 单字汉字，`valid_balanced_clean.tsv` ZH BF% `0.986%`）与 `shortlist_k512_12k_v3.json`（`1,585.8 KiB`，`5,592` 条目，基于 `594,772` 唯一句对，前 90% 拟合后 10% token 覆盖率 `90.89%`，`valid_balanced_clean` 覆盖率 `89.90%`）。
- [x] **CUDA Triton 融合解码与基准工具链**：完成 `ada_ssru_smem.py`、`bench_ada_smem.py`、`bench_gpu_l2.py` 与 `eval.py --fast_decode`。
- [x] **429k / v2.1 494k 零署名语料包、`mix-v1` 基线与可复现 Stage 2 配比**：完成 `scripts/rebuild_balanced_mix.py`、`scripts/rebuild_v2_two_stage.py`、`scripts/build_stage2_mix.py`、`scripts/build_paired_stage2.py` 及 `docs/STAGE2_MIXES.md`；已发布 `mix-v1` 基线（FLORES-200 dev BLEU 18.02 / chrF++ 13.07）。
- [x] **沙盒 CPU 冒烟与基线测速**：已在 Intel Xeon Platinum 8481C（2 逻辑核）完成 6L–12L 动态 INT8 测速、Lexical Shortlist 压缩验证（覆盖率 `94.15%`，投影计算量压缩 `105.0×`）及三分支零 NaN 收敛验证，结果回填至 `README.md`。
- [ ] **新架构完整 GPU 长训稳定性与内核对齐验证（Issue `#1` / `#2`）**：在单卡 GPU 上从全新 Stage 1 跑通 Stage 1 → Stage 2 + QAT 过渡，追踪 `loss`、`grad_norm`、`max_abs_logit` 与有效 token 数，并核对 CUDA/Triton 数值等价与 4 核 CPU 吞吐回归。
- [ ] **Colab CLI 一键训练冒烟**：在 Colab 免费 T4 上验证 `pan_phase2_colab.ipynb`（`USE_ZERO_ATTRIB_PD = True`）、`train.py --fp16` 与 `distill_pipeline.py --model glm-5.3-flash --reasoning_effort low --scorer chrf_mbr` 端到端链路畅通。

### 定量验收闸门（Gate 1）

| 验收维度 | 硬性指标 | 当前状态 / 实测值 |
| :--- | :--- | :--- |
| **训练稳定性** | 合成语序重排任务下 `ssru`、`ctc`、`ctc_refine`（含 `--qat`）全部零 NaN 稳定收敛 | **已达标**（Loss 稳定下降：`ssru 4.74→3.74`、`ctc 6.58→4.89`、`ctc_refine 13.24→9.76`） |
| **INT8 体积红线** | `10L-SSRU` / `10L-CTC` 预估 INT8 体积 `<= 14.0 MB`（共享层模式 `<= 9.0 MB`） | **已达标**（`v2.1 16k/512`: `11.01 MiB`；`v3 12k/768`: `12.07 MiB`；共享层: `7.88 MiB`） |
| **CPU `batch=1` 基线** | PyTorch Dynamic INT8 参考实现（`src=24→24`）吞吐 `> 1,000 tok/s`（P50 `< 24 ms`） | **已达标**（2 核沙盒实测：`10L-SSRU 13.98 ms / 1,717 tok/s`，`10L-CTC 8.01 ms / 2,997 tok/s`） |

---

## Phase 2：Colab GPU 零署名百万级蒸馏与 A/B 淘汰赛

**核心目标**：在真实语对（首发 `En↔Zh`，随后扩展 `En↔Ja` / `En↔De`）上基于 **Public Domain / CC0 / 自合成零署名语料** 构建 `2M–5M` 高纯度 LLM 蒸馏语料，在统一预算与隔离离线评测协议下完成三种解码器的科学 A/B 对比，锁定生产主力拓扑。

### 关键交付物
- **商用零署名百万级蒸馏数据集**（完整合规白名单与命令见 [docs/DISTILLATION_AND_DATA.md](DISTILLATION_AND_DATA.md) 与 [docs/ARCHITECTURE.md §3.1](ARCHITECTURE.md)）：
  - 源语料经 `prepare_corpus.py`（`Q01`–`Q05`, `--strict_pd_only`）清洗去污，使用 `GLM-5.3-Flash` / 本地 vLLM `Gemma 4 12B/26B` 合成并经 `distill_pipeline.py`（`--scorer chrf_mbr`）提纯（**严禁使用 `CC-BY-NC-SA` 的 `wmt22-cometkiwi-da`**）；`FLORES-200` / `WMT24++` 严格隔离。
  - 词表对照：兼容 `v2.1`（`V=16,384, d_ff=512`）与新版 `v3`（干净 `V=12,288, d_ff=768`），视需求对照 `V=32,768`。
- **统一 A/B 对照实验矩阵**（Colab L4/A100，`bf16` + 长度分桶）：
  1. `Pan-10L-1L-SSRU`（`d=256, d_ff=512`）
  2. `Pan-10L-1Step-CTC`（`2×` 上采样 + 1L 双向薄层）
  3. `Pan-10L-2Step-Refine`（1L 草稿 + 1L 条件精修）
  4. 外部对照基线：同体积经典 Bergamot Tiny/Base 模型
- **三档句长延迟报告**：在标准 4 核 CPU、`batch=1` 下实测短句（8 tok）、常规句（24 tok）与长句（64 tok）的 P50 / P95 延迟与 tok/s。

### 定量验收闸门（Gate 2）

| 验收维度 | 硬性指标（以首发 `En↔Zh` 隔离评测集 `FLORES-200 devtest` / `WMT24++` 为准） |
| :--- | :--- |
| **FLORES-200 COMET (`wmt22-comet-da`, `Apache-2.0` 离线评测专用)** | 主力模型（预期 `10L-1L-SSRU`）相对同体积 Bergamot 基线 **`+1.5` COMET 以上**（目标绝对值 `>= 82.0`）；`1-Step CTC` 或 `2-Step Refine` 与 `1L-SSRU` 落差 `<= 1.2` COMET |
| **FLORES-200 chrF++** | 主力模型相对同体积 Bergamot 基线 **`+2.0` chrF++ 以上**，无明显漏译/复读退化 |
| **INT8 体积红线** | 主力模型纯权重 INT8 体积 **`<= 16.0 MB`**（`V=16,384` 目标 `<= 12.5 MB`） |
| **4 核 CPU `batch=1` 延迟（PyTorch/ONNX INT8）** | 常规 24-token 句：`1L-SSRU` **P50 `<= 28 ms` / P95 `<= 38 ms`**；`1-Step CTC` **P50 `<= 15 ms` / P95 `<= 22 ms`** |

---

## Phase 3：QAT INT8 / INT4 定型与多语对规模化

**核心目标**：通过 QAT 尾段微调消除量化精度折损，完成词法 Shortlist 极致调优，探索 `W4A8` 超轻量边界，并量产首批 6 个标准语对模型包。

### 关键交付物
- **QAT 生产定型权重**：对 Phase 2 胜出拓扑执行最后 `10–15%` 步数 Per-Channel 权重 INT8 + 逐 token 动态 `quint8` 激活 QAT（`--qat_per_token`，可选 `--qat_act_start_ratio` 从 Weight-only 平滑过渡至 Weight+Activation），压制 SwiGLU 激活离群值。
- **紧凑二进制词法 Shortlist**：结合 `eflomal` / `fast_align` 词对齐与教师注意力先验生成短列表，完成 `K=64 / 128 / 256` 质量-延迟扫描，默认锁定 `K=128` 零掉点配置。
- **W4A8（Group-wise INT4）压缩探索**：验证 `group_size=32/64` INT4 权重 + INT8 激活，探索将完整单语对压缩至 **`6–8 MB`**（适配移动端/MCU）。
- **首批 6 语对标准化发布**：`en-zh`、`zh-en`、`en-ja`、`ja-en`、`en-de`、`en-fr`，附完整 FLORES-200 评测卡与 SHA-256 校验清单。

### 定量验收闸门（Gate 3）

| 验收维度 | 硬性指标 |
| :--- | :--- |
| **QAT 量化无损性（FLORES-200）** | QAT INT8 相对 FP16/BF16 参考模型：**`ΔCOMET < 0.20`** 且 **`ΔchrF++ < 0.30`**；接入 `K=128` Shortlist 后额外 **`ΔCOMET < 0.10`** |
| **单语对打包体积红线** | 完整发布包（INT8 权重 + SentencePiece 词表 + 压缩 Shortlist）严格控制在 **`10–20 MB`**；超轻量 `W4A8` / 共享层分支 **`<= 8.0 MB`** |
| **4 核 CPU `batch=1` 延迟（导出前参考）** | `K=128` Shortlist 启用后，24-token 句解码阶段延迟较全词表下降 **`>= 3.0×`**，端到端 P50 **`<= 24 ms`** / P95 **`<= 34 ms`** |

---

## Phase 4：`.pan` 二进制权重导出与原生 SIMD 引擎对接

**核心目标**：彻底剥离 Python / PyTorch 运行时开销，通过统一的 64B 对齐二进制容器格式 `.pan` 将模型零拷贝接入纯 Go、C++20 与 WebAssembly SIMD128 原生推理引擎，兑现 4 核 CPU `batch=1` **>1,000 tok/s** 的终极工程指标。

### 4.1 `.pan` v1 二进制权重对接规范

为使纯 Go（`CGO_ENABLED=0` + Plan 9 汇编）、C++20 与浏览器 WASM 引擎共享单一权威权重产物，`.pan` 文件采用**小端序、64 字节对齐、支持零拷贝 `mmap` 与 Go `fs.FS` 嵌入**的分段布局：

| 段偏移 / 区域 | 对齐要求 | 二进制结构与字段约定 |
| :--- | :---: | :--- |
| **1. Fixed Header (64 B)** | `64 B` | `magic[8] = "PAN1\0\0\0\0"`、`format_ver (u32)`、`flags (u32, 含 W8A8_PER_CH / W4A8_G32 / TIED_EMB / SHARE_ENC)`、`n_tensors (u32)`、`config_offset/len (u64)`、`spm_offset/len (u64)`、`shortlist_offset/len (u64)`、`tensor_dir_offset (u64)`、`header_crc32 (u32)` |
| **2. Model Config JSON** | `64 B` | 完整序列化 `NMTConfig`（含 `vocab_size`, `d_model`, `n_heads`, `d_ff`, `enc_layers`, `dec_layers`, `decoder_type`, `share_enc_layers`, `ctc_upsample`, `ctc_refine_layers`, `rope_base`, `pad_id`, `bos_id`, `eos_id`, `unk_id`, 以及 `qk_norm`, `learnable_qk`, `rms_tied_head`, `ssru_soft_bound`, `decoder_res_scale`, `depth_scaled_init`, `unshared_enc_norms`, `qat_per_token`） |
| **3. Embedded SentencePiece** | `64 B` | 原始 SentencePiece `.model` 二进制流，支持单文件离线加载，无需外部词表路径依赖 |
| **4. Compressed Shortlist** | `64 B` | CSR 紧凑结构：`global_top_k (u16[G])` + `row_offsets (u32[V+1])` + `col_ids (u16[NNZ])`，推理时按源句去重合并并 64-对齐裁剪至 `K` |
| **5. Tensor Directory** | `64 B` | 每条记录含：`name_hash / name`、`dtype`（`INT8_SYM_CH` / `INT4_G32` / `FP32`）、`ndim`、`shape[4]`、`data_offset`、`scale_offset`、`nbytes` |
| **6. Tensor Payload** | **`64 B` 强对齐** | 权重与缩放因子分离存储，满足直接 `mmap` 映射给 AVX2 / AVX-512 / NEON / WASM SIMD 向量加载指令 |

#### 数值与量化契约（跨引擎一致性核心）
1. **Per-Channel 对称 INT8 权重**：严格对齐 `model.py` 中 `fake_quant_per_channel_int8` 定义——每输出通道存 `int8[out, in]`（范围 `[-127, 127]`）与对应 `fp32[out]` 的 `scale = max(|W_row|) / 127.0`；反量化公式为 $\hat{W}_{i,j} = q_{i,j} \cdot \text{scale}_i$。
2. **Tied Embedding 单份存储**：仅存储一份 `embed.weight`（Per-Row INT8 + `fp32[V]` scales），同时服务于输入查表、全词表 `lm_head` 以及 Shortlist 子矩阵 gather。
3. **FP32 保护张量**：所有 `RMSNorm.weight`（含 `unshared_enc_norms=True` 时的 `encoder_norms`）、`SSRU.proj.bias` 与可学习 QK 增益 `addr_scale` 均以原始 `FP32` 存储；开启 `rms_tied_head` 时，`logit_scale / ‖E[i]‖₂` 离线折叠进输出行缩放系数；RoPE 三角表由引擎按 `rope_base` 启动时预计算，不占文件体积。
4. **ISA 微核重排策略**：`.pan` 磁盘格式保持平台无关的行主序（Row-Major），由各原生引擎在加载阶段（`< 10 ms`）一次性按目标微核完成内存重排（如 x86 AVX-512 `VNNI vpdpbusd` 4-byte 分组、ARM64 `I8MM SMMLA` `2×8×2` 分块、WASM `i32x4.dot_i16x8_s`），兼顾单文件分发与峰值 SIMD 利用率。

### 4.2 目标原生推理引擎交付物
- **纯 Go 零 CGO 引擎（`package pan`）**：`CGO_ENABLED=0` + Plan 9 汇编 SIMD 微核（运行时自动探测 AVX-512 VNNI / AVX2 / ARM64 NEON SDOT 并保留纯 Go 回退）；编码器采用 4 核持久化无锁 `WorkerPool`，`1L-SSRU` 小算子采用单核内联执行；暴露极简流式/单句 API 与可选 HTTP `DynamicBatcher`。
- **C++20 轻量推理库**：零第三方重依赖，支持 `mmap` 加载 `.pan`，供桌面客户端与移动端（iOS/Android JNI）集成。
- **WebAssembly SIMD128 产物**：编译为单 `.wasm` + 浏览器 Cache API / OPFS 缓存 `.pan`，支持纯前端离线毫秒级网页与实时字幕翻译。
- **黄金数值校验集（`golden_vectors.bin`）**：随导出脚本生成固定测试句的 Encoder 隐藏态、Step-0 Logits 与贪心输出序列，纳入 Go / C++ / WASM 的 CI 回归测试。

### 定量验收闸门（Gate 4）

| 验收维度 | 硬性指标（最终发布红线） |
| :--- | :--- |
| **跨运行时数值等价性** | 原生引擎（Go / C++ / WASM）与 PyTorch QAT 参考实现相比：Encoder 隐藏态 Cosine Similarity **`> 0.999`**、测试集贪心输出 Token 一致率 **`> 99.5%`**、FLORES-200 **`ΔCOMET < 0.05`** |
| **冷启动与体积红线** | `.pan` 容器元数据开销 **`< 1%`**，整包体积维持 **`10–20 MB`**；`mmap` 加载 + 微核重排冷启动时间 **`< 20 ms`** |
| **4 核 CPU `batch=1` 延迟（`1L-SSRU`）** | 通用 4 核 x86-64（AVX2/VNNI）与 ARM64（Apple Silicon / NEON SDOT）实测 24-token 句：**吞吐 `> 1,000 tok/s`**，**P50 `< 24 ms`**，**P95 `< 32 ms`** |
| **4 核 CPU `batch=1` 延迟（`1-Step CTC`）** | 同环境实测 24-token 句：**吞吐 `> 2,000 tok/s`**，**P50 `< 12 ms`**，**P95 `< 18 ms`** |
