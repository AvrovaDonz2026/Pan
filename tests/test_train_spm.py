"""CPU tests for clean-vocab train_spm.py controls and V=12,288 / d_ff=768 model config."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import train_spm


class TrainSpmTests(unittest.TestCase):
    def test_clean_text_for_vocab_and_flatten(self):
        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "sample.tsv"
            out_txt = Path(tmp) / "flat.txt"
            tsv.write_text(
                "Hello\u200b   world---------------foo````bar\t你好\ufeff世界……。。。\n"
                "====" + "======" + "\t\u200b\u200c\n"
                "Clean sentence.\t干净句子。\n",
                encoding="utf-8",
            )
            stats = train_spm.flatten_inputs_to_corpus(
                [tsv], out_txt, input_mode="tsv", clean_vocab_noise=True
            )
            lines = out_txt.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines,
                [
                    "Hello world--foo`bar",
                    "你好世界……。。。",
                    "==",
                    "Clean sentence.",
                    "干净句子。",
                ],
            )
            self.assertEqual(stats["cleaned_lines_modified"], 4)
            self.assertEqual(stats["dropped_empty_after_clean"], 1)
            self.assertEqual(stats["flattened_training_sentences"], 5)

    def test_dry_run_exports_new_vocab_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            tsv = Path(tmp) / "pair.tsv"
            prefix = Path(tmp) / "pan_test_12k"
            tsv.write_text("Test ---- line\t测试====文本\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = train_spm.main(
                    [
                        "--input",
                        str(tsv),
                        "--model_prefix",
                        str(prefix),
                        "--vocab_size",
                        "12288",
                        "--character_coverage",
                        "0.999",
                        "--max_sentencepiece_length",
                        "12",
                        "--clean_vocab_noise",
                        "--dry_run",
                    ]
                )
            self.assertEqual(rc, 0)
            cfg_path = Path(f"{prefix}.train_config.json")
            self.assertTrue(cfg_path.is_file())
            payload = json.loads(cfg_path.read_text(encoding="utf-8"))
            kw = payload["spm_train_kwargs"]
            self.assertEqual(kw["vocab_size"], 12288)
            self.assertEqual(kw["max_sentencepiece_length"], 12)
            self.assertTrue(kw["split_by_unicode_script"])
            self.assertTrue(kw["split_by_number"])
            self.assertTrue(kw["add_dummy_prefix"])
            self.assertTrue(payload["input_stats"]["clean_vocab_noise"])
            self.assertEqual(payload["input_stats"]["cleaned_lines_modified"], 2)

    def test_audit_vocab_counts_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp) / "synthetic.vocab"
            pieces = [
                "<pad>\t0",
                "<s>\t0",
                "</s>\t0",
                "<unk>\t0",
                "<0x00>\t0",
                "<0xE4>\t0",
                "▁hello\t-1",
                "Hello\t-2",
                "▁internationalization\t-3",
                "的\t-1",
                "▁我们\t-2",
                "人工\t-2",
                "机器翻译\t-4",
                "人工智能\t-4",
                "---------------\t-5",
                "。”\t-5",
                "123\t-3",
            ]
            vocab.write_text("\n".join(pieces) + "\n", encoding="utf-8")
            report = train_spm.audit_vocab(vocab)
            self.assertEqual(report["total_pieces"], len(pieces))
            self.assertEqual(report["special_pieces"], 4)
            self.assertEqual(report["byte_fallback"], 2)
            self.assertEqual(report["ascii_alpha"], 3)
            self.assertEqual(report["ascii_len_gt_12"], 1)
            self.assertEqual(report["ascii_extra_variants"], 1)
            self.assertEqual(report["cjk_1char"], 1)
            self.assertEqual(report["cjk_multi"], 4)
            self.assertEqual(report["cjk_3plus"], 2)
            self.assertEqual(report["cjk_4plus"], 2)
            self.assertEqual(report["cjk_dummy_prefix"], 1)
            self.assertEqual(report["multi_punct_combos"], 2)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = train_spm.main(["--audit_vocab", str(vocab)])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["multi_punct_combos"], 2)


class V3ConfigAndParityTests(unittest.TestCase):
    def test_v3_12k_dff768_param_budget_and_ada_parity(self):
        try:
            import torch
            from ada_ssru_smem import AdaSSRUFastDecoder
            from model import (
                DeepThinNMT,
                NMTConfig,
                count_component_parameters,
                estimate_model_size,
            )
        except ImportError as exc:
            self.skipTest(f"torch/model unavailable: {exc}")

        torch.manual_seed(0)
        cfg = NMTConfig(
            vocab_size=12288,
            d_model=256,
            n_heads=4,
            qk_norm=True,
            d_ff=768,
            enc_layers=10,
            dec_layers=1,
            decoder_type="ssru",
            dropout=0.0,
        )
        model = DeepThinNMT(cfg).eval()
        comp = count_component_parameters(model)
        sizes = estimate_model_size(model)
        total = int(sizes["unique_params"])
        self.assertEqual(comp["embed_params"] + comp["enc_params"] + comp["dec_params"], total)
        self.assertLess(total, 13_000_000)
        self.assertGreater(total, 12_000_000)
        self.assertLess(sizes["int8_mb"], 12.5)

        fast_dec = AdaSSRUFastDecoder(model, dtype=torch.float32, use_triton=False)
        src = torch.randint(4, 12288, (1, 8))
        ref_ids, _, _ = model.translate_ssru_greedy(src, max_new_tokens=6)

        enc_out = model.encode(src)
        ck, cv = model.decoder_layers[0].cross_attn.project_kv(enc_out)
        cur = torch.full((1,), cfg.bos_id, dtype=torch.long)
        state = torch.zeros(1, cfg.d_model, dtype=torch.float32)
        fast_seq = []
        for _ in range(6):
            logits, state = fast_dec.step_logits(cur, state, ck, cv)
            nxt_id = int(logits.argmax(dim=-1).item())
            if nxt_id == cfg.eos_id:
                break
            fast_seq.append(nxt_id)
            cur = torch.tensor([nxt_id], dtype=torch.long)
        self.assertEqual(fast_seq, ref_ids)

        # Also verify exact step logits parity with shortlist on batch=2
        src2 = torch.randint(4, 12288, (2, 7))
        cur2 = torch.randint(4, 12288, (2,))
        st0 = torch.randn(2, cfg.d_model) * 0.1
        enc2 = model.encode(src2)
        ck2, cv2 = model.decoder_layers[0].cross_attn.project_kv(enc2)
        h_ref, st_ref = model.decoder_layers[0](
            model.embed(cur2.unsqueeze(1)), enc2, ssru_state=st0, cached_kv=(ck2, cv2)
        )
        logits_ref = model.project_logits(model.dec_norm(h_ref))[:, 0]
        sl_ids = torch.tensor([0, 4, 17, 512, 4096, 12287])
        sl_w_t = fast_dec.shortlist_weights(sl_ids).t().contiguous()
        sl_logits, sl_st = fast_dec.step_logits(cur2, st0, ck2, cv2, shortlist_w_t=sl_w_t)
        torch.testing.assert_close(sl_st, st_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sl_logits, logits_ref[:, sl_ids], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
