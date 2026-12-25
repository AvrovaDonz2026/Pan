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
from model import DeepThinNMT, NMTConfig, SSRU, apply_rope, precompute_rope_cache


def tiny_model(decoder="ssru", **kwargs):
    return DeepThinNMT(NMTConfig(
        vocab_size=32, d_model=64, d_ff=128, n_heads=2, enc_layers=2,
        decoder_type=decoder, dropout=0.0, qk_norm=True, **kwargs,
    ))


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


if __name__ == "__main__":
    unittest.main()
