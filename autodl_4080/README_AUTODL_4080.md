# Pan DeepThinNMT — AutoDL RTX 4080 测试与完整训练指南

## 1. 解压到高速盘（推荐 `/root/autodl-tmp`）

```bash
mkdir -p /root/autodl-tmp/pan_4080
tar -xzf pan-autodl-4080-kit.tar.gz -C /root/autodl-tmp/pan_4080
cd /root/autodl-tmp/pan_4080
```

## 2. 一键环境检查与依赖安装（~30 秒）

```bash
bash pan_repo/autodl_4080/00_setup_autodl.sh
```

## 3. 实测 Ada SMEM-Fused Triton + 硬件 L2 Pinning + CUDA Graph（~1 分钟）

```bash
bash pan_repo/autodl_4080/01_bench_smem_4080.sh
```

该脚本会自动完成：
1. **数值一致性校验**（`logits_cos_sim`, `top1_match_rate` 对比 PyTorch 原生 `SSRUDecoderLayer`）。
2. **`batch = 1, 8, 16, 32, 64, 128` 吞吐与延迟对比**：
   - `Eager FP16`（PyTorch 默认逐算子发射）
   - `CUDA Graph`（消除 Python/CPU launch 开销）
   - `Triton SMEM + L2 Pin (16k)`（融合 `RMSNorm+SSRU+Residual`、`RMSNorm+Q_proj`、`RMSNorm+SwiGLU`，权重打包 1.5 MiB 连续 buffer 并硬件钉死在 L2）
   - `Triton SMEM + L2 Pin + Shortlist k=512`（LM head 压缩至 256 KB，全程 L1/L2 驻留）
3. **静态 W8A8/FP8 导出与 L2 驻留审计**（同时输出 `4080` 64 MiB L2 与目标 `4070m` 32 MiB L2 的审计报告）。

CUDA 单句评测也可直接调用 `eval.py --device cuda --fast_decode`（需要 Triton；编码器 FP32、解码器 FP16，QAT 检查点以浮点权重运行，自动捕获 CUDA Graph）。

### 实测 L1 / L2 缓存命中率（Nsight Compute）

```bash
ncu --metrics l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,dram__bytes.sum \
  --kernel-name-base demangled \
  python3 pan_repo/bench_ada_smem.py \
    --checkpoint checkpoints/best_weights_only.pt --use_ema \
    --batches 64 --decode_steps 16 --iters 2 --warmup 1
```

## 4. 全量 97k 语料完整收敛训练（RTX 4080 BF16 AMP，约 10–15 分钟）

```bash
bash pan_repo/autodl_4080/02_train_full_4080.sh
```

训练配置：`10L+1L` Unshared SSRU（`11.19 MiB` W8A8），默认使用 `--max_tokens "${MAX_TOKENS:-4096}"` 动态填充预算（设 `MAX_TOKENS=0` 可回退固定 `batch=128`），`15,000` steps（~20 epochs），`lr=5e-4`、`--lr_schedule wsd --wsd_decay_ratio 0.4 --decoder_lr_scale 0.5`，最后 10% 启用逐 token 激活 `QAT`（`--qat_start_ratio 0.90`）+ 修复版 `Warmup EMA`，训练完自动跑 `a_ui / b_hard_long / c_entities` 三套评测（GPU + CPU 1-Thread INT8）并导出 `4070m` 与 `4080` 的静态量化包。

如需顺手对比 `8.01 MiB`（2x Shared Encoder）版本在满收敛下的质量差（同样使用 `--max_tokens 4096`、WSD、解码器半速与 `--qat_start_ratio 0.90`，新模型默认开启 `--unshared_enc_norms` 保留每逻辑层独立 `RMSNorm`）：

```bash
bash pan_repo/autodl_4080/03_train_shared_ablation_4080.sh
```

> 如需使用更新的均衡 429k 或 v2.1 494k 两阶段套件，请改用 `scripts/train_balanced_429k_4080.sh` 或 `scripts/train_v2_two_stage_4080.sh`（详见 [../README_BALANCED_429K.md](../README_BALANCED_429K.md)）；配对第二阶段实验见 [../docs/STAGE2_MIXES.md](../docs/STAGE2_MIXES.md)。


## 5. 零归属权语料扩增（97k → 550k+，本地 RTX 4080 vLLM SeqKD）

```bash
# 默认拉取 450,000 条严格 Public Domain / CC0 英文源（ArXiv CC0 + US Gov/Caselaw PD + US-PD-Newspapers）
# 并用本地 Apache-2.0 Qwen2.5-14B-Instruct-AWQ 跑 chrF-MBR + Q12 锚点校验蒸馏（支持断点续跑）
TARGET_NEW=450000 TEACHER_MODEL=Qwen/Qwen2.5-14B-Instruct-AWQ \
  bash pan_repo/autodl_4080/04_expand_dataset_4080.sh

# 如需更高吞吐（16GB 显存更宽裕），可换 Apache-2.0 Qwen3-8B-AWQ：
# TARGET_NEW=450000 TEACHER_MODEL=Qwen/Qwen3-8B-AWQ bash pan_repo/autodl_4080/04_expand_dataset_4080.sh
```

完成后会自动去重合并 `train_full_97k.tsv` → `results_4080/dataset_expansion/train_expanded_full.tsv` 并重建 `shortlist_expanded_k512.json`。


## 6. 本地 vLLM 批量 LLM-as-a-Judge 精筛数据集（16 句/批，支持断点续跑）

```bash
# 筛现有 97k 语料（RTX 4080 本地 vLLM，约 6–10 分钟；自动输出被拒样本供抽检）
bash pan_repo/autodl_4080/05_llm_filter_4080.sh

# 筛扩增后的 550k 全量语料（默认 acc>=4 & flu>=4 & clean==1）
INPUT_TSV=results_4080/dataset_expansion/train_expanded_full.tsv MIN_ACC=4 MIN_FLU=4 \
  bash pan_repo/autodl_4080/05_llm_filter_4080.sh
```

筛完可不重跑模型、直接改阈值二次切分（复用已保存的 `*_scores.jsonl`，0 秒出结果）。
