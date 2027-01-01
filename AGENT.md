# AGENT.md — Pan (`AvrovaDonz2026/pan`) 工程协作与执行规范

> **适用对象**：符合[项目许可条款](LICENSE)的 OpenCode、Command Code、Codex、Antigravity 等 AI Coding Agent 及人类维护者
>
> **适用仓库**：`AvrovaDonz2026/pan`（轻量级端侧 CPU 神经机器翻译模型与蒸馏/训练/量化管线）  
> **生效日期**：2026-12-15｜**最后更新**：2027-01-01  
> **执行原则**：本文档为仓库最高优先级工程契约。任何代码修改、参数调整、脚本新增或文档变更，均须先满足本文档的硬性不变量（Invariants）、接口契约（Contracts）与冒烟验收标准（Definition of Done），方可提交或交付。

---

## 1. 项目目标与硬性工程不变量（Invariants）

Pan 面向**通用 4 核 CPU、单请求无批处理（`batch=1`）**实时翻译场景，核心工程哲学为「深瘦现代编码器 + 极浅解码器 + 序列级 LLM 蒸馏 + QAT INT8/Shortlist 端侧定型」。以下条款为**不可妥协的红线（MUST / MUST NOT）**：

### 1.1 体积与性能红线
- **[INV-SIZE-01] INT8 模型体积红线**：标准配置（`v2.1`: `V=16,384, d_model=256, d_ff=512, 10L Enc + 1L Dec`；或 `v3`: `V=12,288, d_model=256, d_ff=768, 10L Enc + 1L Dec`）量化后权重体积 **MUST** 控制在 **10–20 MB**（当前实测 `v2.1` 约 `11.01 MiB`，`v3` 约 `12.07 MiB`，`12L` 约 `12.26 MB`）。
- **[INV-SIZE-02] 超轻量压缩能力**：**MUST** 持续支持 `--share_enc_layers`（每 2 层编码器共享一组物理权重），确保可将 10L 逻辑深度模型压至 **10 MB 以下**（当前实测 `10L` 开启共享后 `ssru`/`ctc` 约 `7.88 MB`，`ctc_refine` 约 `8.63 MB`）。
- **[INV-PERF-01] 端侧吞吐红线**：4 核 CPU、`batch=1`（常规 `src=24 -> out=24`）量化推理吞吐目标 **> 1,000 tok/s**。
- **[INV-PERF-02] L2/L3 缓存驻留纪律**：解码端工作集须严格受控（`v2.1 1L SSRU` 约 `0.75 MiB`，`v3 1L SSRU` 约 `0.94 MiB`，搭配 `K=128` Shortlist 约 `33 KB`，均驻留单核 L2/SLC）。**MUST NOT** 在缺乏 `batch=1` 4 核 CPU 延迟基准论证的情况下引入多步离散扩散（$T \ge 8$）或重型多层自回归解码器。

### 1.2 架构与数值不变量
- **[INV-ARCH-01] SIMD 与 Cache Line 对齐**：生产配置中 `d_model` 与 `d_ff` **MUST** 为 **64 / 128 的整数倍**（`NMTConfig` 默认 `d_model=256, d_ff=512`；`v3` 配方使用 `d_model=256, d_ff=768`），以匹配 64B Cache Line 及 x86-64 AVX2/VNNI、ARM64 NEON/I8MM 微核；`d_model % n_heads == 0` 且单头维度 `d_head = d_model // n_heads` **MUST** 满足 **`d_head >= 32`**（默认 `n_heads=8, d_head=32`，4080/v2/v3 脚本 `n_heads=4, d_head=64`）。
- **[INV-ARCH-02] 词表共享与安全初始化**：`DeepThinNMT` **MUST** 保持 `self.lm_head.weight is self.embed.weight`（tied-embeddings-all）。词表权重 **MUST** 使用 `nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)` 初始化，且 `pad_id=0` 对应行 **MUST** 显式置零（`self.embed.weight[cfg.pad_id].zero_()`）。`pad_id=0` 在 `ctc` / `ctc_refine` 模式下同时作为 CTC `blank_id`，**MUST NOT** 随意更改默认特殊 Token ID 映射（`pad=0, bos=1, eos=2, unk=3`）。
- **[INV-ARCH-03] QAT 零破坏继承契约**：`QATLinear` **MUST** 继承 `nn.Linear`，并通过 `QATLinear.from_linear()` 直接复用原 `linear.weight` 与 `linear.bias` 的 `Parameter` 对象引用，确保：
  1. `state_dict` 键名与非 QAT 模型 **100% 一致**（FP32/BF16 Checkpoint 与 QAT Checkpoint 可无缝互加载）；
  2. `enable_qat()` 调用后权重绑定指针不被打断（`assert self.lm_head.weight is self.embed.weight` 恒成立）；
  3. 权重伪量化采用按输出通道对称 INT8（`[-127, 127]`）+ STE 直通估计（`fake_quant_per_channel_int8`）；新模型激活伪量化默认按 token 动态 `quint8`（`fake_quant_activation_quint8(..., per_token=True)`），并通过 `quantize_activations` 支持 Weight-only → Weight+Activation 分阶段切换及 `unwrap_qat()` 原地还原。
- **[INV-ARCH-04] 深层数值稳定性**：深瘦编码器残差分支 **MUST** 保留 DeepNorm 缩放 `res_scale = 1.0 / math.sqrt(2.0 * cfg.enc_layers)`，`SSRUDecoderLayer` 默认三支路残差缩放 `1.0 / math.sqrt(3.0 * cfg.dec_layers)`（不缩放缓存递归状态）；新模型默认开启 `depth_scaled_init`、`ssru_soft_bound`（`bound_ssru_update`）、`rms_tied_head`、`learnable_qk` 与共享编码器独立 `encoder_norms`（`unshared_enc_norms`）；编码器逐层清零 padding 位置。敏感算子（`RMSNorm` 内部归约、`SSRU` 遗忘门与递归状态、`RoPE` 旋转、SSRU `cross_entropy`、CTC `log_softmax`）**MUST** 保持 FP32 数值路径；非有限 loss 立即中止，非有限梯度丢弃整次累积窗口并写入 `failure_forensics.pt`（不推进优化器、调度器或 EMA）。
- **[INV-DEP-01] 最小核心依赖原则**：`requirements.txt` 仅允许 `torch>=2.2.0` 与 `numpy>=1.26.0` 作为强依赖。`sentencepiece`、`datasets`、`openai`、`sacrebleu`、`unbabel-comet` **MUST** 保持可选惰性导入，并在缺失时提供可用的零依赖回退（`ByteLevelTokenizer`、内置合成/离线 `--dry_run`、标准库 `urllib`、`ChrFMBRReranker`）。

---

## 2. 代码库地图与不可破坏接口契约

### 2.1 文件职责清单

| 文件路径 | 核心职责 | 维护约束 |
| :--- | :--- | :--- |
| `model.py` | Pan 核心模型库：Per-Channel INT8 权重 + 可选逐 token quint8 激活 QAT（`QATLinear`）、基础算子（`RMSNorm`/`RoPE`/`SwiGLU`/`MHA`/`SSRU`）、`NMTConfig`（含 `qk_norm`/`learnable_qk`/`rms_tied_head`/`ssru_soft_bound`/`decoder_res_scale`/`depth_scaled_init`/`unshared_enc_norms`/`qat_per_token` 开关）、`DeepThinNMT`（支持 `ssru`/`ctc`/`ctc_refine`、`--share_enc_layers` 与独立 `encoder_norms`）及分模块参数统计工具（`count_component_parameters`）。 | 整个仓库的**唯一权威模型实现**；严禁引入第三方非 PyTorch 依赖。 |
| `train.py` | 正式训练与冒烟入口：`--mode smoke` 与 `--mode train`；内置 `ByteLevelTokenizer` / `SentencePieceWrapper`、`LengthBucketSampler` / `TokenBudgetSampler`（`--max_tokens`）、Cosine / WSD（`--lr_schedule`）与分模块 LR 倍率、Label Smoothing、可选 FP32 `--z_loss_weight`、Grad Accum、EMA、AMP、延迟/分阶段 QAT（`--qat_start_ratio` / `--qat_act_start_ratio`）、非有限梯度整窗丢弃、`--health_gate_*` 早停闸门、`failure_forensics.pt` 与原子化 Checkpoint 续训。 | 必须直接导入同目录 `model.py`；保存 Checkpoint 须通过临时文件 `.pt.tmp` 原子替换。 |
| `prepare_corpus.py` | 源语料清洗、归一化去重与长度分层抽样工具：支持本地 TXT/TSV/JSONL 与 HuggingFace `datasets` 流式拉取（`--hf_dataset`/`--hf_streaming`），输出标准 TSV 供 `distill_pipeline.py` 使用，内置零网络依赖 `--dry_run` 离线仿真。 | `datasets` 必须惰性导入；`--dry_run` 须在无外网与零可选依赖环境下退出码 `0`。 |
| `train_spm.py` | 16k/12k 共享 SentencePiece 词表训练、噪声清洗与契约校验器：支持 `--max_sentencepiece_length`、`--add_dummy_prefix`、`--split_by_unicode_script`、`--split_by_number`、`--clean_vocab_noise`（仅作用于训练语料）与独立 `--audit_vocab` 质量审计模式，强制校验 `pad=0, bos=1, eos=2, unk=3` 与 `NMTConfig` 一致。 | `sentencepiece` 必须惰性导入；`--dry_run` 与 `--audit_vocab` 须在纯标准库环境下可用；严禁破坏 `[INV-ARCH-02]` 特殊 Token ID 顺序。 |
| `distill_pipeline.py` | 序列级 LLM 蒸馏管线：OpenAI 兼容并发客户端（SDK + `urllib` 回退）、多句 JSON 打包（`--batch_sentences`）、RPM 限速、启发式清洗过滤（空/标点/源句拷贝/语种感知长度比/n-gram 循环）、可插拔 MBR/QE 重排（`ChrFMBRReranker`/`CometKiwiScorer`/`HybridMBRCometReranker`）、JSONL 增量续传与 `--dry_run` 离线仿真。 | 保持无外部依赖即可跑通 `--dry_run`；API 批量 JSON 解析失败必须安全回退逐句调用。商用训练数据筛选默认用 `ChrFMBRReranker`，**严禁**使用非商用的 `CometKiwiScorer`（`wmt22-cometkiwi-da`, `CC-BY-NC-SA`）。 |
| `eval.py` | 统一质量与 `batch=1` CPU 延迟评测入口：加载 `train.py` Checkpoint（支持 `--use_ema`、`--spm_model`、`--shortlist`、`--int8`），支持本地 `--input_tsv` 或 `--flores200`（`--flores_split`/`--src_lang`/`--tgt_lang`），计算 BLEU/chrF++/可选 `--comet` 与端侧吞吐并导出 `--report_json`，内置 16 条 EN-ZH `--dry_run`。 | `sacrebleu` / `datasets` / `unbabel-comet` 必须惰性导入；必须直接复用 `model.py`。 |
| `shortlist_and_quant.py` | 离线词法 Shortlist 构建器（`pmi_cond`/`cond_prob`/`dice`、压缩 JSON 导出、覆盖率评估）+ 动态 INT8 量化导出与 `batch=1` 多深度（`6/8/10/12L`）CPU 延迟扫描器。 | 动态加载顺序优先本地 `model.py`，次选 `deep_thin_nmt_poc.py`；不破坏 `BenchRow` Markdown 基准输出格式。 |
| `run_ab_experiment.sh` | 三路解码器 A/B/C 淘汰赛一键编排脚本（`set -euo pipefail`）：支持 `--smoke`（本地 2 核 CPU 极速闭环冒烟）与默认正式模式（Colab T4/L4 固定 `10L Enc, d=256, d_ff=512`，默认 `MAX_TOKENS=4096`，依次跑完 `ssru`/`ctc`/`ctc_refine` 基础训练 + QAT 微调 + `eval.py` 统一评测与汇总表）。 | 保持可执行权限（`chmod +x`）；正式模式仅通过环境变量接收路径与超参，严禁硬编码凭证或私有路径。 |
| `ada_ssru_smem.py` / `bench_ada_smem.py` / `bench_gpu_l2.py` | 通用 CUDA Triton SMEM 融合 `1L-SSRU` 解码器（供 `eval.py --fast_decode`）、CUDA Graph + L2 Pinning 基准及 GPU L2 工作集分析（支持 `--vocab_size` 与 `--d_ff`）。 | `bench_gpu_l2.py` 必须把 `model.encoder_norms` 计入 `enc_params`；`ada_ssru_smem.py` 须保持与 `model.py` 数值对齐。 |
| `scripts/` | `429k` / `v2.1` / `v3` 两阶段训练脚本（`train_balanced_429k_4080.sh` / `train_v2_two_stage_4080.sh` / `train_v3_12k_dff768.sh`）、词表/Shortlist 构建（`build_spm_and_shortlist_12k.sh` 等）与 Stage 2 配比生成器（`rebuild_v2_two_stage.py`、`build_stage2_mix.py`、`build_paired_stage2.py`）。 | 未经许可不要修改 `scripts/build_paired_stage2.py`（已发布固定 SHA-256）；编辑指令泄漏过滤统一放在 `scripts/rebuild_v2_two_stage.py`。 |
| `tests/` | CPU 回归测试集：`test_training_stability.py`、`test_paired_stage2.py`、`test_train_spm.py`（词表清洗/审计、`--dry_run`、`V=12,288 / d_ff=768` 参数预算与 `AdaSSRUFastDecoder` 对齐）。 | 无需外网与大型训练语料即可在 CPU 上完整运行（**34 项测试**）。 |
| `README_BALANCED_429K.md` / `docs/STAGE2_MIXES.md` / `docs/DISTILLATION_AND_DATA.md` | `429k`/`v2.1`/`v3` 训练套件指南、Stage 2 固定配比/SHA-256 复现规范与零署名 PD/CC0 蒸馏流水线文档。 | 改动训练配方或数据构建时同步更新。 |
| `deep_thin_nmt_poc.py` | 单文件零依赖 PoC 原型（仅依赖 `torch`），用于独立复现合成重排收敛与 `ssru` vs `ctc` 动态 INT8 基准对比。 | 保持单文件自包含、不依赖同目录其他 `.py` 文件，作为轻量化对照基准保留。 |
| `requirements.txt` | 依赖声明：核心最小依赖（`torch>=2.2.0`, `numpy>=1.26.0`）与注释化的可选依赖分组（`sentencepiece`、`datasets`、`openai`、`sacrebleu`、`unbabel-comet`）。 | 未经明确批准，禁止将可选依赖提升为无条件强依赖。 |
| `README.md` | 项目总览、架构对比表、一条龙实战闭环命令、Colab 训练命令与实测基准数据表。 | 须与 CLI 参数、默认超参及实测数据严格同步；不得删减已有实测基准数字与 Mermaid 图。 |
| `docs/ARCHITECTURE.md` | 深度技术架构白皮书：Deep & Thin 拓扑、SIMD/Cache 对齐、GEMM vs GEMV、L2 驻留、解码器取舍、蒸馏与 QAT 原理。 | 架构设计或默认配置变更时须同步修订。 |
| `docs/ROADMAP.md` | Phase 1–4 研发路线图与各阶段量化退出门槛（直至原生 Go/C++/WASM SIMD 引擎）。 | 阶段里程碑状态或退出指标变更时更新。 |

### 2.2 不可破坏的公共接口契约（Breaking Change 禁区）

修改以下符号签名、返回值结构或序列化格式前，**MUST** 先全仓检查调用方并获得明确变更许可：

1. **`model.py` 核心契约**：
   - `VALID_DECODER_TYPES = ("ssru", "ctc", "ctc_refine")`
   - `NMTConfig`：字段默认值（`vocab_size=16384, d_model=256, n_heads=8, d_ff=512, enc_layers=10, dec_layers=1, decoder_type="ssru", share_enc_layers=False, ctc_upsample=2, ctc_refine_layers=1, max_len=256, pad_id=0, bos_id=1, eos_id=2, unk_id=3`）以及 `to_dict()` / `from_dict(data)`（`from_dict` 须保持向前兼容、忽略未知字段；对于新增稳定化开关 `qat_per_token`、`ssru_soft_bound`、`decoder_res_scale`、`rms_tied_head`、`learnable_qk`、`depth_scaled_init`、`unshared_enc_norms`，缺失时默认回退 `False` 以兼容旧检查点）。
   - `QATLinear(nn.Linear)` 与 `QATLinear.from_linear(linear, qat_enabled=True, quantize_activations=True)`、`fake_quant_per_channel_int8(weight, eps=1e-8)`、`set_module_qat(module, enabled=True, quantize_activations=True) -> int`。
   - `DeepThinNMT` 公开方法：
     - `enable_qat(enabled: bool = True, quantize_activations: bool = True) -> int`、`unwrap_qat() -> int`
     - `encode(src_ids, src_mask=None) -> Tensor`
     - `forward(src_ids, tgt_in_ids=None, src_mask=None)`（`ssru`/`ctc` 返回 logits；`ctc_refine` 返回 `(logits1, logits2)`）
     - `forward_ssru` / `forward_ctc` / `forward_ctc_refine`
     - `translate_ssru_greedy(src_ids, max_new_tokens=64, shortlist_ids=None) -> Tuple[List[int], float, float]`（返回 `(out_tokens, t_enc_sec, t_dec_sec)`，供 `shortlist_and_quant.py` 与 `eval.py` 直接调用）
     - `translate_ctc_greedy(src_ids) -> Tuple[List[int], float, float]`
     - `translate_ctc_refine_greedy(src_ids) -> Tuple[List[int], float, float]`
     - `translate_greedy(src_ids, max_new_tokens=64, shortlist_ids=None) -> Tuple[List[int], float, float]`
     - `ctc_collapse(raw_ids: List[int], blank_id: int = 0) -> List[int]`
   - `count_unique_parameters(model) -> int`、`count_component_parameters(model) -> Dict[str, int]` 与 `estimate_model_size(model) -> Dict[str, float]`（按对象 `id(p)` 去重，防止绑定词表与共享层重复计参）。

2. **`train.py` Checkpoint Schema 契约**：
   - `save_checkpoint()` 写入的字典键集合 **MUST** 保留：`config`、`model_state_dict`、`optimizer_state_dict`、`scheduler_state_dict`、`ema_state_dict`、`step`、`epoch`、`best_loss`、`qat_enabled`、`args`（并兼容附加键：`qat_quantize_activations`、`rng_state`、`cuda_rng_state`、`scaler_state_dict`、`epoch_progress`、`health_state`）。

3. **`distill_pipeline.py` 与 `shortlist_and_quant.py` 扩展契约**：
   - `BaseTeacher`（`generate`, `generate_batch`）、`CandidateReranker`（`score_candidates`, `select_best`）、`DistillationPipeline.run(samples, checkpoint_jsonl=None, resume=False)`。
   - `LexicalShortlistBuilder`：`fit`、`build_sentence_shortlist(src_ids, max_size=None, exclude_ids=())`、`evaluate_coverage`、`save_json`、`load_json`。

4. **数据准备、词表、评测与编排脚本契约**：
   - `prepare_corpus.py`：**MUST** 支持 `--dry_run` 与 `--output <tsv>`，输出标准 UTF-8 TSV 供 `distill_pipeline.py` 直接消费。
   - `train_spm.py`：**MUST** 支持 `--input`、`--model_prefix`、`--vocab_size`、`--dry_run` 与独立 `--audit_vocab`（此时 `--input` 可省略），并强制校验 `pad_id=0, bos_id=1, eos_id=2, unk_id=3` 与 `NMTConfig` 对齐。
   - `eval.py`：**MUST** 支持 `--dry_run --int8`、`--decoder`、`--checkpoint`、`--use_ema`、`--spm_model`、`--input_tsv`、`--flores200` 与 `--report_json`，直接加载 `train.py` 产出的 `best.pt`/`latest.pt`。
   - `run_ab_experiment.sh`：**MUST** 支持 `--smoke` 与默认正式模式（环境变量契约：`DATA_TSV`、`SPM_MODEL`、`VAL_TSV`、`OUT_DIR`），正式模式固定 `10L Enc (d=256, d_ff=512)` 依次跑完 `ssru` / `ctc` / `ctc_refine` 基础训练 + QAT 微调 + `eval.py` 统一评测。

---

## 3. 标准验证与冒烟协议（Definition of Done）

**每次提交或交付任务前，Agent 必须按顺序执行以下全部验证命令（或在仅修改文档时说明跳过项），全部退出码为 `0` 且满足通过标准方可视为完成。** 所有临时输出统一写入 `/tmp/pan_ci`（或 `/tmp/pan_ab_smoke`），严禁在仓库目录残留测试产物。

### Step 1：全仓 Python 语法与 Shell 脚本静态检查
```bash
python3 -m py_compile \
  model.py \
  train.py \
  prepare_corpus.py \
  train_spm.py \
  distill_pipeline.py \
  eval.py \
  shortlist_and_quant.py \
  ada_ssru_smem.py \
  bench_ada_smem.py \
  bench_gpu_l2.py \
  deep_thin_nmt_poc.py \
  scripts/rebuild_v2_two_stage.py \
  scripts/build_stage2_mix.py \
  scripts/build_paired_stage2.py \
  tests/test_training_stability.py \
  tests/test_paired_stage2.py \
  tests/test_train_spm.py

bash -n \
  run_ab_experiment.sh \
  scripts/build_spm_and_shortlist_12k.sh \
  scripts/train_balanced_429k_4080.sh \
  scripts/train_v2_two_stage_4080.sh \
  scripts/train_v3_12k_dff768.sh && test -x run_ab_experiment.sh
```
- **通过标准**：退出码 `0`，无语法错误或警告；`run_ab_experiment.sh` 具备可执行权限；检查结束后确保仓库中无未清理的 `__pycache__/`。

### Step 2：`train.py --mode smoke` 全分支回归（SSRU / CTC / CTC-Refine + QAT + Resume）

可用 `python3 -m unittest discover -s tests -v`（**34 项 CPU 回归测试**）验证动态分批、非有限梯度、FP32 递归、深度缩放初始化、共享层独立 norm、分阶段 QAT 与续训一致性、Z-loss 累积一致性、早停健康闸门、编辑指令泄漏过滤、词表清洗审计及 `V=12,288 / d_ff=768` 对齐。新训练默认开启 `--qk_norm`，可用 `--no-qk_norm` 关闭。加入 `--max_tokens 4096`（别名 `--max-tokens`）后改用每侧填充位置预算，设为 0 时按 `--batch_size` 分批。
```bash
rm -rf /tmp/pan_ci && mkdir -p /tmp/pan_ci/ckpt_ssru

# 2.1 SSRU + QAT + EMA + Checkpoint 保存
python3 train.py \
  --mode smoke --decoder ssru \
  --d_model 128 --n_heads 4 --d_ff 256 --enc_layers 6 --dec_layers 1 \
  --smoke_samples 256 --batch_size 32 --epochs 2 --max_steps 16 \
  --qat --ema --save_dir /tmp/pan_ci/ckpt_ssru --log_every 8

# 2.2 SSRU + QAT 断点续训（--resume）验证
python3 train.py \
  --mode smoke --decoder ssru \
  --smoke_samples 256 --batch_size 32 --epochs 3 --max_steps 24 \
  --qat --ema --resume /tmp/pan_ci/ckpt_ssru/latest.pt \
  --save_dir /tmp/pan_ci/ckpt_ssru --log_every 8

# 2.3 CTC + QAT + 跨层共享（--share_enc_layers）
python3 train.py \
  --mode smoke --decoder ctc \
  --d_model 128 --n_heads 4 --d_ff 256 --enc_layers 6 --dec_layers 1 \
  --smoke_samples 256 --batch_size 32 --epochs 2 --max_steps 16 \
  --qat --share_enc_layers --log_every 8

# 2.4 CTC-Refine + QAT 联合优化
python3 train.py \
  --mode smoke --decoder ctc_refine \
  --d_model 128 --n_heads 4 --d_ff 256 --enc_layers 6 --dec_layers 1 \
  --smoke_samples 256 --batch_size 32 --epochs 2 --max_steps 16 \
  --qat --log_every 8

# 2.5（可选）共享编码器独立 norm + 分阶段 QAT + Z-loss 冒烟
python3 train.py \
  --mode smoke --share_enc_layers \
  --d_model 64 --n_heads 2 --d_ff 128 --enc_layers 4 \
  --max_steps 4 --batch_size 8 \
  --qat --qat_start_ratio 0.25 --qat_act_start_ratio 0.75 \
  --z_loss_weight 1e-4 --log_every 2
```
- **通过标准**：
  - 四个必跑命令（及可选 2.5）均退出码 `0`，全程无 `NaN`/`Inf` 异常；
  - 启动日志输出分模块参数统计 `Breakdown: N_emb=... | N_enc=... | N_dec=...`；
  - 日志明确打印 `[QAT] Activated ... STE QAT ... on ... Linear layers.`，且权重绑定断言通过；
  - 2.2 明确打印 `[Resume] Restored state: starting at epoch=..., global_step=16` 并正常推进至 `step 24`；
  - `ctc_refine` 同时输出 `l1` 与 `l2` 联合损失；2.5 输出 `Weight-only -> Weight+Activation` 切换与 `z:` 指标。

### Step 3：`distill_pipeline.py` 批量打包与增量续传验证
```bash
# 3.1 首次 dry-run（batch_sentences=4，写入 JSONL checkpoint 与 TSV）
python3 distill_pipeline.py \
  --dry_run \
  --batch_sentences 4 \
  --output_tsv /tmp/pan_ci/distilled.tsv \
  --output_jsonl /tmp/pan_ci/distilled.jsonl

# 3.2 二次 --resume 幂等续传校验（应全部命中缓存、0 新增 API 批次）
python3 distill_pipeline.py \
  --dry_run \
  --batch_sentences 4 \
  --output_tsv /tmp/pan_ci/distilled.tsv \
  --output_jsonl /tmp/pan_ci/distilled.jsonl \
  --resume
```
- **通过标准**：
  - 3.1 输出 `total=8, resumed=0, new=8 (api_batches=2)` 且过滤掉故意构造的损坏样本（`kept=7/8`）；
  - 3.2 输出 `total=8, resumed=8, new=0 (api_batches=0)`，验证增量续传逻辑无重复请求与数据丢失。

### Step 4：`shortlist_and_quant.py` 词法 Shortlist 与 INT8 延迟回归检查
```bash
python3 shortlist_and_quant.py \
  --mode both \
  --shortlist_out /tmp/pan_ci/lexical_shortlist.json \
  --enc_layers 6 10 \
  --decoders ssru ctc \
  --vocab_size 16384 \
  --d_model 256 --n_heads 8 --d_ff 512 --dec_layers 1 \
  --shortlist_k 128 \
  --warmup 3 --iters 10
```
- **通过标准**：
  - `Model Source` 指向当前仓库内的 `model.py`；
  - Shortlist Held-out Token 覆盖率保持在 `~94%` 量级，投影矩阵压缩比 `~100×`；
  - `10L SSRU` 预估 INT8 体积约 `11.01 MB`、`batch=1` 吞吐在 2–4 核常规 x86/ARM CPU 上稳定 **> 1,000 tok/s**（无明显延迟倒退）。

### Step 5：语料准备、16k 词表、统一评测与三路编排闭环冒烟
```bash
# 5.1 语料准备离线冒烟
python3 prepare_corpus.py --dry_run --output /tmp/pan_ci/prepared.tsv

# 5.2 词表契约与审计校验（--dry_run 与 --audit_vocab 无需安装 sentencepiece）
python3 train_spm.py \
  --input /tmp/pan_ci/distilled.tsv \
  --model_prefix /tmp/pan_ci/spm_16k \
  --vocab_size 16384 \
  --dry_run
python3 train_spm.py --audit_vocab data/pan_12k_v3.vocab

# 5.3 统一评测离线 INT8 冒烟
python3 eval.py --dry_run --int8 --report_json /tmp/pan_ci/eval_dry.json

# 5.4 一键三路 A/B/C 淘汰赛全链路冒烟（输出至 /tmp/pan_ci/ab_smoke）
OUT_DIR=/tmp/pan_ci/ab_smoke ./run_ab_experiment.sh --smoke
```
- **通过标准**：
  - `prepare_corpus.py --dry_run`、`train_spm.py --dry_run` 与 `eval.py --dry_run --int8` 均在无外网环境下退出码 `0`；
  - `./run_ab_experiment.sh --smoke` 顺序跑通 Stage 1–4（语料 → 蒸馏 → `ssru`/`ctc`/`ctc_refine` QAT 冒烟训练 → INT8 对比评测汇总表）且退出码 `0`。

### Step 6：工作区洁净度清理
```bash
rm -rf /tmp/pan_ci /tmp/pan_ab_smoke __pycache__
git status --short
```
- **通过标准**：无 `__pycache__`、无临时 `.pt`/`.tsv`/`.jsonl`/`lexical_shortlist.json` 残留在仓库目录。

---

## 4. 蒸馏、Colab 与安全操作规范

### 4.1 LLM 蒸馏 API 默认最佳实践
调用 `distill_pipeline.py` 连接在线/自建 OpenAI 兼容网关（OpenCode Go、Command Code、OpenRouter、vLLM、SGLang、Z.ai 等）时，**MUST** 遵循以下默认配置：

1. **多句 JSON 打包**：默认设置 `--batch_sentences 10` 至 `20`（推荐 `12–16`），将单次请求吞吐放大 10–20×，大幅降低网关请求计数与首包延迟（若模型返回非对齐 JSON，代码会自动安全回退到逐句请求）。
2. **抑制过度思考开销**：面对支持推理强度的模型（如 `glm-5.3-flash` 等），翻译任务默认设置 `--reasoning_effort low`（非推理模型保持 `none`），避免长思维链拖垮吞吐与配额。
3. **速率与并发控制**：始终显式配置 `--rpm`（与账号/网关配额匹配）及合理 `--concurrency`（通常 `2–8`），防止触发 429 限流风暴。
4. **强制增量落盘与断点续传**：所有非测试性质的蒸馏任务 **MUST** 同时传入 `--output_jsonl <path>` 与 `--resume`，每个批次完成后即刻 `flush` 落盘，断线重跑零浪费。
5. **自定义网关头**：如需传递会话或路由 Header（如 `--extra_header "x-opencode-session: pan-distill-01"`），使用可重复的 `--extra_header "Key: Value"` 参数；API Key 统一通过环境变量 `OPENAI_API_KEY` 注入，避免在 Shell 历史或日志中明文暴露 `--api_key`。

标准生产调用模板（示例）：
```bash
export OPENAI_API_KEY="<your-key-via-env-only>"
python3 distill_pipeline.py \
  --input data/mono_en.tsv \
  --output_tsv data/distilled_en_zh.tsv \
  --output_jsonl data/distilled_en_zh.jsonl \
  --resume \
  --api_base "https://<gateway-host>/v1" \
  --model "glm-5.3-flash" \
  --batch_sentences 16 \
  --reasoning_effort low \
  --num_candidates 4 \
  --concurrency 4 \
  --rpm 60 \
  --extra_header "x-opencode-session: pan-en-zh-v1"
```

### 4.2 Colab GPU 训练操作规范
- 使用单命令入口拉起训练，优先启用 `--save_dir` 指向持久化存储（如 Google Drive 挂载路径），并设置 `--save_every` 与 `--resume` 防止 Colab 运行时回收导致进度丢失：
  ```bash
  colab run --gpu T4 train.py -- \
    --mode train \
    --train_data /content/drive/MyDrive/pan/distilled_en_zh.tsv \
    --valid_data /content/drive/MyDrive/pan/valid_en_zh.tsv \
    --spm_model /content/drive/MyDrive/pan/spm_16k.model \
    --decoder ssru --enc_layers 10 --dec_layers 1 --d_model 256 --d_ff 512 \
    --batch_size 128 --grad_accum 2 --ema \
    --save_dir /content/drive/MyDrive/pan/ckpts/ssru_10l --save_every 500
  ```
- CUDA 环境下 `train.py` 自动选择 BF16 或 FP16 + `GradScaler`。正式训练推荐搭配 `--max_tokens 4096 --lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5` 与延迟 QAT（`--qat --qat_start_ratio 0.90`）。单独启动低学习率 QAT 微调阶段时，用 `--resume <fp_best.pt> --reset_scheduler --qat --qat_start_ratio 0 --lr 1e-4`。常规续训保留优化器状态。
- 进行三路解码器同数据对比时，优先通过 `DATA_TSV=... SPM_MODEL=... VAL_TSV=... OUT_DIR=... ./run_ab_experiment.sh` 统一编排基础训练、QAT 微调与 `eval.py` 评测，确保三路超参与数据完全一致。

### 4.3 严格安全与仓库卫生红线
- **[SEC-01] 零凭证入库**：**严禁**将任何 API Key、GitHub PAT（`ghp_*`/`github_pat_*`）、私有网关凭证、Bearer Token、内部认证 Cookie 或含敏感 Token 的 `--extra_header` 硬编码进源代码、测试脚本、Markdown 文档、配置文件或 Git 提交历史。文档中一律使用 `<your-key>`、`https://<gateway-host>/v1` 等占位符。
- **[SEC-02] 禁止提交二进制与临时产物**：除 `MANIFEST.json` 登记、通过 Git LFS 正式纳管的 `data/` 版本化语料包外，**严禁**向仓库提交以下内容：
  - Python 缓存：`__pycache__/`、`*.pyc`、`*.pyo`；
  - 模型权重与临时断点：`*.pt`、`*.pt.tmp`、`*.pth`、`*.ckpt`、`*.safetensors`；
  - 未纳管的本地临时输出与草稿目录：`work/`、`runs/`、`publish/`、`/tmp/` 产物及临时生成的 `*.tsv`/`*.jsonl`/`*.model`/`*.vocab`/`lexical_shortlist.json`。
- **[SEC-03] 最小改动原则**：除非任务明确要求，否则不要修改与当前任务无关的文件，尤其不要在未授权情况下改动 `deep_thin_nmt_poc.py` 的单文件零依赖基准或破坏已有 Checkpoint 兼容性。

### 4.4 文档同步规则（Doc-as-Code）
以下任意变更发生时，**MUST** 在同一次提交中同步更新对应文档，禁止「代码已改、文档滞后」：

| 触发变更 | 必须同步更新的文档 | 核对要点 |
| :--- | :--- | :--- |
| 新增、重命名或删除任意 CLI 参数 | `README.md`、`AGENT.md`（若涉及冒烟/蒸馏模板） | 确保文档内所有命令与 `argparse` 定义 100% 一致（例如 `train.py` 使用 `--mode smoke` 而非不存在的 flag）。 |
| 修改默认超参（`NMTConfig` / `train.py` / `distill_pipeline.py`） | `README.md`、`docs/ARCHITECTURE.md` | 更新参数量估算、INT8 体积表、L2 工作集测算与默认配置说明。 |
| 实测延迟、吞吐、Shortlist 覆盖率或冒烟收敛数据变动 | `README.md` | 注明测试 CPU 型号、逻辑核数、线程数、PyTorch 版本、序列长度与量化方式。 |
| 阶段目标完成或新增研发阶段/退出门槛 | `docs/ROADMAP.md` | 勾选已完成交付物，并附上可复现的验证依据。 |
