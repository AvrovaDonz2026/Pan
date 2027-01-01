"""CPU regression tests for training stability. No external corpora required."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train
from ada_ssru_smem import AdaSSRUFastDecoder
from model import (DeepThinNMT, NMTConfig, RMSNorm, SSRU, _parallel_ssru_scan, apply_rope,
                   bound_ssru_update, count_component_parameters, estimate_model_size,
                   fake_quant_activation_quint8, normalize_qk, precompute_rope_cache)
from scripts import rebuild_v2_two_stage


def tiny_model(decoder="ssru", **kwargs):
    config = dict(
        vocab_size=32, d_model=64, d_ff=128, n_heads=2, enc_layers=2,
        decoder_type=decoder, dropout=0.0, qk_norm=True,
    )
    config.update(kwargs)
    return DeepThinNMT(NMTConfig(**config))


class TrainingStability(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_budget_coverage_shuffle_and_tail(self):
        lengths = [2] * 33 + [3] * 21 + [5] * 4 + [7, 11, 13]
        sampler = train.TokenBudgetSampler(lengths, 32)
        first = list(sampler)
        self.assertEqual(len(first), len(sampler))
        self.assertEqual(sorted(i for b in first for i in b), list(range(len(lengths))))
        for batch in first:
            self.assertLessEqual(len(batch) * max(lengths[i] for i in batch), 32)
        second = list(sampler)
        self.assertNotEqual(first, second)
        resumed = train.TokenBudgetSampler(lengths, 32)
        resumed.epoch = 1
        self.assertEqual(list(resumed), second)
        self.assertEqual(sorted(map(len, train.TokenBudgetSampler([2] * 17, 32))), [8, 9])
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            train.TokenBudgetSampler([33], 32)

    def test_budget_counts_eos_and_ctc_frames(self):
        pairs = [([4, 5, 6], [8, 9, 10])] * 4
        args = train.build_arg_parser().parse_args(["--max-tokens", "10"])
        self.assertEqual(len(train.make_batch_sampler(pairs, tiny_model().cfg, args, False)), 2)
        self.assertEqual(len(train.make_batch_sampler(pairs, tiny_model("ctc").cfg, args, False)), 4)

    def test_filter_whole_pairs_and_ctc_repeats(self):
        tok = train.ByteLevelTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.tsv"
            path.write_text("abcde\txy\na\txyzzz\na\txx\na\txy\nab\txxy\n", encoding="utf8")
            data = train.ParallelTextDataset(str(path), tok, max_len=4, ctc_upsample=2)
            self.assertEqual([(tok.decode(s), tok.decode(t)) for s, t in data], [("a", "xy"), ("ab", "xxy")])
            self.assertEqual(len(train.ParallelTextDataset(str(path), tok, max_len=4)), 3)

    def test_bf16_gate_and_cache(self):
        ssru = SSRU(64)
        with torch.no_grad():
            ssru.proj.weight.zero_()
            ssru.proj.bias[:64].fill_(1)
            ssru.proj.bias[64:].fill_(7)
        x = torch.ones(1, 192, 64, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, state = ssru(x)
            _, first = ssru(x[:, :1])
            _, rest = ssru(x[:, 1:], first)
        self.assertEqual(state.dtype, torch.float32)
        self.assertEqual(out.dtype, x.dtype)
        self.assertGreater(first.min().item(), 0)
        torch.testing.assert_close(state, rest)
        state.sum().backward()
        self.assertTrue(torch.isfinite(ssru.proj.bias.grad).all())
        self.assertGreater(ssru.proj.bias.grad[64:].abs().min().item(), 0)

        model = tiny_model().bfloat16()
        cos, sin = model._get_rope(192, x.device)
        self.assertEqual(cos.dtype, torch.float32)
        ref = precompute_rope_cache(192, 32)
        q = torch.randn(1, 2, 192, 32).bfloat16()
        torch.testing.assert_close(apply_rope(q, cos, sin), apply_rope(q.float(), *ref).bfloat16())

    def test_padding_and_tied_head_under_qat(self):
        model = tiny_model(share_enc_layers=True)
        original = model.state_dict()
        model.enable_qat()
        model.load_state_dict(original, strict=True)
        self.assertIs(model.embed.weight, model.lm_head.weight)
        ids = torch.tensor([[4, 5, 0], [4, 5, 6]])
        enc = model.encode(ids, ids.ne(0))
        self.assertTrue(torch.isfinite(enc).all())
        self.assertEqual(enc[0, 2].count_nonzero().item(), 0)

    def test_per_token_qat_isolates_outliers_and_preserves_ste(self):
        x = torch.tensor([[[0.01, -0.02, 0.003], [0., 0., 0.]],
                          [[-1e4, 1e4, 2.], [1., 2., 3.]]], requires_grad=True)
        quantized = fake_quant_activation_quint8(x)
        torch.testing.assert_close(quantized[0, 0], x[0, 0], atol=0.00006, rtol=0)
        torch.testing.assert_close(quantized[0, 1], torch.zeros(3))
        self.assertFalse(torch.equal(quantized[0, 0], fake_quant_activation_quint8(x, False)[0, 0]))
        quantized.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_bounded_ssru_state_and_scaled_residual(self):
        layer = tiny_model(dec_layers=2).decoder_layers[0]
        with torch.no_grad():
            layer.ssru.proj.weight.zero_()
            layer.ssru.proj.bias[:64].fill_(10)
            layer.ssru.proj.bias[64:].zero_()
            layer.cross_attn.o_proj.weight.zero_()
            layer.ffn.w_down.weight.zero_()
        x = torch.ones(1, 1, 64)
        out, state = layer(x, x)
        torch.testing.assert_close(state, torch.full_like(state, 5 / 101**0.5))
        torch.testing.assert_close(out, x + state[:, None] / 6**0.5)

    def test_temperature_and_normalized_head_with_zero_blank(self):
        model = tiny_model()
        src = torch.tensor([[4, 5, 6]])
        tgt = torch.tensor([[1, 7]])
        logits = model(src, tgt)
        logits.square().mean().backward()
        self.assertTrue(torch.isfinite(model.embed.weight.grad).all())
        self.assertGreater(model.logit_scale.grad.item(), 0)
        attn = model.decoder_layers[0].cross_attn
        self.assertTrue((attn.addr_scale.grad.abs() > 0).all())
        with torch.no_grad():
            h = torch.randn(2, 64)
            expected = model.project_logits(h)
            model.embed.weight[5].mul_(100)
            model.logit_scale.fill_(2)
            torch.testing.assert_close(model.project_logits(h), expected * 2)
            memory = model.encode(src)
            attn.addr_scale.copy_(torch.tensor([0.5, 2.0]))
            q = model.embed(tgt)
            torch.testing.assert_close(attn(q, kv_in=memory), attn(q, cached_kv=attn.project_kv(memory)))

    def test_shortlist_matches_full_output_including_refinement(self):
        src = torch.tensor([[4, 5, 6]])
        for decoder in ("ssru", "ctc", "ctc_refine"):
            model = tiny_model(decoder).eval()
            model.enable_qat()
            shortlist = torch.tensor([4, 0, 11, 5])
            ids, weight = model._prepare_shortlist(shortlist)
            h = torch.randn(2, 3, 64)
            torch.testing.assert_close(model._shortlist_logits(h, weight), model.project_logits(h)[..., ids])
            full = model.translate_greedy(src, max_new_tokens=5)[0]
            short = model.translate_greedy(src, max_new_tokens=5, shortlist_ids=torch.arange(32))[0]
            self.assertEqual(full, short)

    def test_legacy_config_preserves_raw_head_and_recurrence(self):
        legacy = NMTConfig.from_dict(dict(vocab_size=32, d_model=64, d_ff=128, n_heads=2,
                                          enc_layers=2, dropout=0.0, qk_norm=True))
        old = DeepThinNMT(legacy)
        state = old.state_dict()
        self.assertFalse(any(key.endswith(("logit_scale", "addr_scale")) for key in state))
        model = DeepThinNMT(NMTConfig.from_dict(legacy.to_dict()))
        model.load_state_dict(state, strict=True)
        h = torch.randn(2, 64)
        torch.testing.assert_close(model.project_logits(h), h @ old.embed.weight.T)
        layer = model.decoder_layers[0]
        x = h[:, None]
        u, gate = layer.ssru.proj(layer.norm1(x)).chunk(2, dim=-1)
        expected = x + (1 - gate.sigmoid()) * u
        expected = expected + layer.cross_attn(layer.norm2(expected), kv_in=x)
        expected = expected + layer.ffn(layer.norm3(expected))
        torch.testing.assert_close(layer(x, x)[0], expected)

    def test_wsd_group_rates_and_final_update(self):
        model = tiny_model()
        args = train.build_arg_parser().parse_args(["--lr", "0.01", "--encoder_lr_scale", "0.8",
                                                   "--decoder_lr_scale", "0.5", "--embed_lr_scale", "0.3"])
        opt = train.build_optimizer(model, args, None)
        sched = train.get_wsd_schedule(opt, 2, 8, 0.1, 0.25)
        groups = {id(p): g for g in opt.param_groups for p in g["params"]}
        enc = model.encoder_layers[0].attn
        dec = model.decoder_layers[0].cross_attn
        for param in (model.embed.weight, enc.addr_scale, dec.addr_scale, model.logit_scale):
            self.assertEqual(groups[id(param)]["weight_decay"], 0)
        for factor in (0.5, 1, 1, 1, 1, 1, 0.55, 0.1):
            for param, peak in ((enc.q_proj.weight, 0.008), (dec.q_proj.weight, 0.005),
                                (model.logit_scale, 0.005), (model.embed.weight, 0.003)):
                self.assertAlmostEqual(groups[id(param)]["lr"], factor * peak)
            opt.step()
            sched.step()

    def test_wsd_mid_epoch_resume_matches_uninterrupted_qat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = ["train.py", "--smoke_samples", "20", "--ema", "--log_every", "0"]
            def run(folder, extra):
                argv = common + ["--save_dir", str(root / folder)] + extra
                with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=False), \
                        contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                return torch.load(root / folder / "latest.pt", weights_only=True)

            full = run("full", ["--d_model", "64", "--d_ff", "128", "--n_heads", "2", "--enc_layers", "1",
                                "--batch_size", "2", "--grad_accum", "2", "--max_steps", "6", "--save_every", "3",
                                "--lr_schedule", "wsd", "--decoder_lr_scale", "0.5", "--wsd_decay_ratio", "0.5",
                                "--qat", "--qat_start_ratio", "0.75"])
            resumed = run("resumed", ["--resume", str(root / "full" / "step_000003.pt")])
            self.assertTrue(resumed["qat_enabled"])
            self.assertEqual(full["scheduler_state_dict"], resumed["scheduler_state_dict"])
            torch.testing.assert_close(full["model_state_dict"], resumed["model_state_dict"], rtol=0, atol=0)
            torch.testing.assert_close(full["ema_state_dict"]["shadow"], resumed["ema_state_dict"]["shadow"], rtol=0, atol=0)

    def test_accumulation_matches_joint_batch(self):
        pairs = [([4, 5, 6], [7]), ([7, 8, 9, 10], [9, 9, 10]), ([8, 9], [8, 7])]
        for decoder in ("ssru", "ctc", "ctc_refine"):
            with self.subTest(decoder=decoder):
                model = tiny_model(decoder)
                def loss(batch):
                    return train.compute_batch_loss(
                        model, batch, torch.device("cpu"), torch.nn.CTCLoss(reduction="none"),
                        0.1, 0.5, False, torch.float32,
                    )[0]
                full = train.collate_nmt(pairs)
                loss(full).backward()
                expected = model.embed.weight.grad.clone()
                model.zero_grad()
                batches = [train.collate_nmt([pair]) for pair in pairs]
                window, counts = next(train.accumulation_windows(batches, model.cfg, 4))
                self.assertEqual(sum(counts), 9 if decoder == "ssru" else 6)
                for batch, count in zip(window, counts):
                    (loss(batch) * (count / sum(counts))).backward()
                torch.testing.assert_close(model.embed.weight.grad, expected, atol=1e-5, rtol=1e-4)

    def test_legacy_and_grouped_optimizer(self):
        model = tiny_model()
        args = train.build_arg_parser().parse_args([])
        old = torch.optim.AdamW(model.parameters(), lr=0.003).state_dict()
        ckpt = {"optimizer_state_dict": old}
        opt = train.build_optimizer(model, args, ckpt)
        opt.load_state_dict(old)
        self.assertEqual(len(opt.param_groups), 1)
        args.reset_scheduler = True
        opt = train.build_optimizer(model, args, ckpt)
        decay, no_decay = opt.param_groups
        self.assertEqual(no_decay["weight_decay"], 0)
        self.assertTrue(any(p is model.embed.weight for p in no_decay["params"]))
        self.assertTrue(all(p.ndim >= 2 for p in decay["params"]))
        self.assertEqual(len(decay["params"] + no_decay["params"]), len(list(model.parameters())))

    def test_gradient_failure_does_not_advance_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            seen = 0
            def inject(grad):
                nonlocal seen
                seen += 1
                return torch.full_like(grad, float("inf")) if seen == 1 else grad

            def factory(cfg):
                model = DeepThinNMT(cfg)
                model.embed.weight.register_hook(inject)
                return model

            argv = ["train.py", "--mode", "smoke", "--smoke_samples", "12", "--batch_size", "2",
                    "--grad_accum", "2", "--d_model", "64", "--n_heads", "2", "--d_ff", "128",
                    "--enc_layers", "1", "--ema", "--max_steps", "1", "--save_dir", tmp]
            with patch.object(sys, "argv", argv), patch.object(train, "DeepThinNMT", factory), \
                    patch("torch.cuda.is_available", return_value=False), contextlib.redirect_stdout(io.StringIO()):
                train.main()
            self.assertEqual(seen, 4)
            failure = torch.load(Path(tmp) / "failure_forensics.pt", weights_only=True)
            self.assertEqual(failure["step"], 0)
            ckpt = torch.load(Path(tmp) / "latest.pt", weights_only=True)
            self.assertEqual(ckpt["step"], 1)
            self.assertEqual(ckpt["scheduler_state_dict"]["last_epoch"], 1)
            self.assertEqual(ckpt["ema_state_dict"]["num_updates"], 1)
            for state in ckpt["optimizer_state_dict"]["state"].values():
                self.assertEqual(state["step"].item(), 1)
                self.assertTrue(torch.isfinite(state["exp_avg"]).all())
            for value in ckpt["model_state_dict"].values():
                self.assertTrue(torch.isfinite(value).all())

    def test_persistent_bad_gradients_abort_without_checkpoint(self):
        # A one-batch epoch must neither save invalid weights nor reset the failure counter.
        def factory(cfg):
            model = DeepThinNMT(cfg)
            model.embed.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
            return model

        with tempfile.TemporaryDirectory() as tmp:
            argv = ["train.py", "--smoke_samples", "2", "--d_model", "64", "--d_ff", "128",
                    "--enc_layers", "1", "--n_heads", "2", "--max_steps", "1", "--save_dir", tmp]
            with patch.object(sys, "argv", argv), patch.object(train, "DeepThinNMT", factory), \
                    patch("torch.cuda.is_available", return_value=False), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Repeated non-finite gradients"):
                    train.main()
            failure = torch.load(Path(tmp) / "failure_forensics.pt", weights_only=True)
            self.assertEqual((failure["epoch"], failure["step"]), (3, 0))
            self.assertFalse((Path(tmp) / "latest.pt").exists())
            self.assertFalse((Path(tmp) / "best.pt").exists())

    def test_depth_scaled_init_and_legacy_compat(self):
        legacy_cfg = NMTConfig.from_dict(dict(vocab_size=32, d_model=64, d_ff=128, n_heads=2, enc_layers=4))
        self.assertFalse(legacy_cfg.depth_scaled_init)
        self.assertFalse(legacy_cfg.unshared_enc_norms)

        torch.manual_seed(7)
        unscaled = tiny_model(enc_layers=4, dec_layers=2, depth_scaled_init=False)
        torch.manual_seed(7)
        scaled = tiny_model(enc_layers=4, dec_layers=2, depth_scaled_init=True)

        enc_scale = (2.0 * 4) ** -0.5
        dec_scale = (3.0 * 2) ** -0.5
        torch.testing.assert_close(
            scaled.encoder_layers[0].attn.o_proj.weight,
            unscaled.encoder_layers[0].attn.o_proj.weight * enc_scale,
        )
        torch.testing.assert_close(
            scaled.encoder_layers[0].ffn.w_down.weight,
            unscaled.encoder_layers[0].ffn.w_down.weight * enc_scale,
        )
        torch.testing.assert_close(
            scaled.decoder_layers[0].ssru.proj.weight,
            unscaled.decoder_layers[0].ssru.proj.weight * dec_scale,
        )
        torch.testing.assert_close(
            scaled.decoder_layers[0].cross_attn.o_proj.weight,
            unscaled.decoder_layers[0].cross_attn.o_proj.weight * dec_scale,
        )
        torch.testing.assert_close(
            scaled.decoder_layers[0].ffn.w_down.weight,
            unscaled.decoder_layers[0].ffn.w_down.weight * dec_scale,
        )
        torch.testing.assert_close(
            scaled.decoder_layers[0].ssru.proj.bias[64:],
            torch.ones(64),
        )

    def test_shared_encoder_unshared_norms_and_legacy_compat(self):
        model = tiny_model(enc_layers=4, share_enc_layers=True, unshared_enc_norms=True)
        self.assertEqual(len(model.encoder_layers), 2)
        self.assertIsNotNone(model.encoder_norms)
        self.assertEqual(len(model.encoder_norms), 4)
        for layer in model.encoder_layers:
            self.assertIsNone(layer.norm1)
            self.assertIsNone(layer.norm2)

        args = train.build_arg_parser().parse_args(
            ["--lr", "0.01", "--encoder_lr_scale", "0.8", "--decoder_lr_scale", "0.5"]
        )
        opt = train.build_optimizer(model, args, None)
        groups = {id(p): g for g in opt.param_groups for p in g["params"]}
        for pair in model.encoder_norms:
            for norm in pair:
                self.assertEqual(groups[id(norm.weight)]["weight_decay"], 0.0)
                self.assertAlmostEqual(groups[id(norm.weight)]["lr"], 0.008)

        src = torch.tensor([[4, 5, 6, 0], [4, 5, 6, 7]])
        tgt = torch.tensor([[1, 7], [1, 8]])
        loss = model(src, tgt).square().mean()
        loss.backward()
        for pair in model.encoder_norms:
            for norm in pair:
                self.assertIsNotNone(norm.weight.grad)
                self.assertTrue(torch.isfinite(norm.weight.grad).all())
                self.assertGreater(norm.weight.grad.abs().sum().item(), 0.0)

        legacy_shared = tiny_model(enc_layers=4, share_enc_layers=True, unshared_enc_norms=False)
        self.assertIsNone(legacy_shared.encoder_norms)
        state = legacy_shared.state_dict()
        reloaded = DeepThinNMT(NMTConfig.from_dict(legacy_shared.cfg.to_dict()))
        reloaded.load_state_dict(state, strict=True)

    def test_component_parameter_accounting(self):
        for decoder in ("ssru", "ctc", "ctc_refine"):
            for share in (False, True):
                with self.subTest(decoder=decoder, share=share):
                    model = tiny_model(decoder, enc_layers=4, share_enc_layers=share)
                    parts = count_component_parameters(model)
                    size_info = estimate_model_size(model)
                    self.assertEqual(
                        parts["embed_params"] + parts["enc_params"] + parts["dec_params"],
                        size_info["unique_params"],
                    )
                    self.assertEqual(size_info["embed_params"], parts["embed_params"])
                    self.assertEqual(size_info["enc_params"], parts["enc_params"])
                    self.assertEqual(size_info["dec_params"], parts["dec_params"])

    def test_staged_qat_weight_only_to_wa_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = ["train.py", "--smoke_samples", "16", "--ema", "--log_every", "0"]

            def run(folder, extra):
                argv = common + ["--save_dir", str(root / folder)] + extra
                with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=False), \
                        contextlib.redirect_stdout(io.StringIO()):
                    train.main()
                return root / folder

            full_dir = run(
                "full",
                [
                    "--d_model", "64", "--d_ff", "128", "--n_heads", "2", "--enc_layers", "1",
                    "--batch_size", "4", "--max_steps", "4", "--save_every", "2",
                    "--qat", "--qat_start_ratio", "0.25", "--qat_act_start_ratio", "0.75",
                ],
            )
            mid_ckpt = torch.load(full_dir / "step_000002.pt", weights_only=True)
            self.assertTrue(mid_ckpt["qat_enabled"])
            self.assertFalse(mid_ckpt["qat_quantize_activations"])

            full_end = torch.load(full_dir / "latest.pt", weights_only=True)
            self.assertTrue(full_end["qat_enabled"])
            self.assertTrue(full_end["qat_quantize_activations"])

            resumed_dir = run("resumed", ["--resume", str(full_dir / "step_000002.pt")])
            resumed_end = torch.load(resumed_dir / "latest.pt", weights_only=True)
            self.assertTrue(resumed_end["qat_enabled"])
            self.assertTrue(resumed_end["qat_quantize_activations"])
            self.assertEqual(full_end["scheduler_state_dict"], resumed_end["scheduler_state_dict"])
            torch.testing.assert_close(full_end["model_state_dict"], resumed_end["model_state_dict"], rtol=0, atol=0)
            torch.testing.assert_close(
                full_end["ema_state_dict"]["shadow"], resumed_end["ema_state_dict"]["shadow"], rtol=0, atol=0
            )

    def test_z_loss_accumulation_parity(self):
        pairs = [([4, 5, 6], [7]), ([7, 8, 9, 10], [9, 9, 10]), ([8, 9], [8, 7])]
        for decoder in ("ssru", "ctc", "ctc_refine"):
            with self.subTest(decoder=decoder):
                model = tiny_model(decoder)
                ctc_fn = torch.nn.CTCLoss(reduction="none")

                def loss_fn(batch, z_w):
                    return train.compute_batch_loss(
                        model, batch, torch.device("cpu"), ctc_fn,
                        0.1, 0.5, False, torch.float32, z_loss_weight=z_w,
                    )

                full = train.collate_nmt(pairs)
                base_loss, base_metrics = loss_fn(full, 0.0)
                total_loss, z_metrics = loss_fn(full, 1e-3)
                self.assertIn("z_loss", z_metrics)
                self.assertGreater(z_metrics["z_loss"], 0.0)
                self.assertGreater(z_metrics["loss"], base_metrics["loss"])

                total_loss.backward()
                expected = model.embed.weight.grad.clone()
                model.zero_grad()

                batches = [train.collate_nmt([pair]) for pair in pairs]
                window, counts = next(train.accumulation_windows(batches, model.cfg, 4))
                for batch, count in zip(window, counts):
                    (loss_fn(batch, 1e-3)[0] * (count / sum(counts))).backward()
                torch.testing.assert_close(model.embed.weight.grad, expected, atol=1e-5, rtol=1e-4)

                # Validation loss remains pure NLL/CE/CTC regardless of z-loss
                eval_loss = train.evaluate_loader(
                    model, [full], torch.device("cpu"), ctc_fn, 0.1, 0.5, False, torch.float32
                )
                self.assertAlmostEqual(eval_loss, float(base_loss.detach().item()), places=5)

    def test_early_health_stop_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "train.py", "--smoke_samples", "16", "--batch_size", "4",
                "--d_model", "64", "--n_heads", "2", "--d_ff", "128", "--enc_layers", "1",
                "--max_steps", "4", "--save_dir", tmp,
                "--health_gate_min_step", "1", "--health_gate_max_loss", "0.01",
                "--health_gate_patience", "2",
            ]
            with patch.object(sys, "argv", argv), patch("torch.cuda.is_available", return_value=False), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Early health stop-gate triggered"):
                    train.main()
            failure = torch.load(Path(tmp) / "failure_forensics.pt", weights_only=True)
            self.assertEqual(failure["reason"], "Early health stop-gate triggered")
            self.assertEqual(failure["step"], 2)
            self.assertFalse((Path(tmp) / "latest.pt").exists())
            self.assertFalse((Path(tmp) / "best.pt").exists())

    def test_edit_instruction_leak_filter(self):
        long_en = "The trusts provided in pertinent part: " + "x" * 200
        self.assertTrue(rebuild_v2_two_stage.is_edit_instruction_leak(long_en, "将 '行使' 替换为 '行使'。"))
        self.assertTrue(rebuild_v2_two_stage.is_edit_instruction_leak(long_en, "改为“1亿美元”。"))
        self.assertFalse(
            rebuild_v2_two_stage.is_edit_instruction_leak(
                "Revise to read: A material is accumulated speculatively if it is stored before recycling.",
                "修改为：如果某种材料在回收利用前被积存，则视为“投机性积存”。",
            )
        )
        self.assertFalse(
            rebuild_v2_two_stage.is_edit_instruction_leak(
                "Replace the old token with a new token.",
                "将旧令牌替换为新令牌。",
            )
        )
        filtered = rebuild_v2_two_stage.filter_leak(
            [(long_en, "将 '行使' 替换为 '行使'。"), ("Hello world.", "你好，世界。")],
            set(),
        )
        self.assertEqual(filtered, [("Hello world.", "你好，世界。")])

    def test_ssru_parallel_scan_matches_sequential_fwd_and_bwd(self):
        def seq_ref(u, f, state):
            c = torch.zeros(u.size(0), u.size(2), dtype=u.dtype) if state is None else state
            outs = []
            for t in range(u.size(1)):
                c = f[:, t] * c + (1.0 - f[:, t]) * u[:, t]
                outs.append(c)
            return torch.stack(outs, dim=1), c

        for seq_len in (1, 2, 7, 16, 65, 192):
            for with_state in (False, True):
                with self.subTest(T=seq_len, with_state=with_state):
                    u1 = torch.randn(3, seq_len, 32, requires_grad=True)
                    f_raw = torch.randn(3, seq_len, 32)
                    f1 = torch.sigmoid(f_raw).clone().detach().requires_grad_(True)
                    s1 = torch.randn(3, 32, requires_grad=True) if with_state else None

                    u2 = u1.detach().clone().requires_grad_(True)
                    f2 = f1.detach().clone().requires_grad_(True)
                    s2 = s1.detach().clone().requires_grad_(True) if with_state else None

                    y1, c1 = seq_ref(u1, f1, s1)
                    y2, c2 = _parallel_ssru_scan(u2, f2, s2)
                    torch.testing.assert_close(y2, y1, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(c2, c1, atol=1e-5, rtol=1e-5)

                    (y1.square().mean() + c1.mean()).backward()
                    (y2.square().mean() + c2.mean()).backward()
                    torch.testing.assert_close(u2.grad, u1.grad, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(f2.grad, f1.grad, atol=1e-5, rtol=1e-5)
                    if with_state:
                        torch.testing.assert_close(s2.grad, s1.grad, atol=1e-5, rtol=1e-5)

    def test_fused_rmsnorm_rope_and_bound_parity(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 5, 64, dtype=dtype, requires_grad=True)
                norm = RMSNorm(64)
                y = norm(x)
                xf = x.float()
                ref = (xf * xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()).to(dtype) * norm.weight
                atol = 1e-6 if dtype == torch.float32 else 2e-2
                torch.testing.assert_close(y, ref, atol=atol, rtol=atol)

                q_ref = (xf * xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()).to(dtype)
                torch.testing.assert_close(normalize_qk(x), q_ref, atol=atol, rtol=atol)

                b_ref = (xf * torch.rsqrt(1.0 + xf.square().mean(-1, keepdim=True))).to(dtype)
                torch.testing.assert_close(bound_ssru_update(x), b_ref, atol=atol, rtol=atol)

                cos, sin = precompute_rope_cache(8, 32)
                xr = torch.randn(2, 2, 5, 32, dtype=dtype)
                c = cos[:5][None, None]
                s = sin[:5][None, None]
                x1, x2 = xr[..., 0::2].float(), xr[..., 1::2].float()
                rope_ref = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2).to(dtype)
                torch.testing.assert_close(apply_rope(xr, cos, sin), rope_ref, atol=atol, rtol=atol)
                with torch.inference_mode():
                    torch.testing.assert_close(apply_rope(xr, cos, sin), rope_ref, atol=atol, rtol=atol)

    def test_ada_fast_decoder_cpu_parity_with_new_defaults(self):
        model = tiny_model("ssru", dec_layers=1).eval()
        fast_dec = AdaSSRUFastDecoder(model, dtype=torch.float32, use_triton=False)
        for batch_size in (1, 4):
            with self.subTest(batch_size=batch_size):
                src = torch.randint(4, 32, (batch_size, 7))
                cur = torch.randint(4, 32, (batch_size,))
                state = torch.randn(batch_size, 64) * 0.1
                enc_out = model.encode(src)
                ck, cv = model.decoder_layers[0].cross_attn.project_kv(enc_out)

                h_ref, st_ref = model.decoder_layers[0](
                    model.embed(cur.unsqueeze(1)), enc_out, ssru_state=state, cached_kv=(ck, cv)
                )
                logits_ref = model.project_logits(model.dec_norm(h_ref))[:, 0]
                logits_fast, st_fast = fast_dec.step_logits(cur, state, ck, cv)
                torch.testing.assert_close(st_fast, st_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(logits_fast, logits_ref, atol=1e-5, rtol=1e-5)

                sl_ids = torch.tensor([0, 4, 7, 11, 19])
                sl_w_t = fast_dec.shortlist_weights(sl_ids).t().contiguous()
                sl_logits, sl_st = fast_dec.step_logits(cur, state, ck, cv, shortlist_w_t=sl_w_t)
                torch.testing.assert_close(sl_st, st_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(sl_logits, logits_ref[:, sl_ids], atol=1e-5, rtol=1e-5)

    def test_compute_batch_loss_uses_module_call(self):
        pairs = [([4, 5, 6], [7, 8])]
        batch = train.collate_nmt(pairs)
        ctc_fn = torch.nn.CTCLoss(reduction="none")
        for decoder in ("ssru", "ctc", "ctc_refine"):
            with self.subTest(decoder=decoder):
                model = tiny_model(decoder)
                called = False

                def pre_hook(_mod, _args, _kwargs):
                    nonlocal called
                    called = True

                handle = model.register_forward_pre_hook(pre_hook, with_kwargs=True)
                try:
                    train.compute_batch_loss(
                        model, batch, torch.device("cpu"), ctc_fn, 0.05, 0.5, False, torch.float32
                    )
                finally:
                    handle.remove()
                self.assertTrue(called)


if __name__ == "__main__":
    unittest.main()
