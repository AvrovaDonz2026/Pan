"""Local tests for Stage 2 selection, without model files or training corpora."""

import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts import build_paired_stage2 as mix


class Tokenizer:
    def encode(self, texts, **kwargs):
        return [[1, 2, 3] if text != "重复" else [1, 1, 1, 1] for text in texts]


class Stage2Mix(unittest.TestCase):
    def test_quota_and_replay_limit(self):
        self.assertEqual(sum(n for n, _ in mix.MAIN.values()), 400_000)
        self.assertEqual(sum(n for n, _ in mix.SYNTHETIC.values()), 120_000)
        draw = mix.sample_main(list(range(5)), 8, random.Random(42))
        self.assertEqual(set(draw[:5]), set(range(5)))
        self.assertEqual(len(draw), 8)
        self.assertEqual(max(Counter(draw).values()), 2)
        self.assertEqual(draw, mix.sample_main(list(range(5)), 8, random.Random(42)))
        with self.assertRaises(ValueError):
            mix.sample_main([1, 2], 5, random.Random(42))

    def test_expansion_keeps_all_candidates_once(self):
        def row(name, line, lengths=(3, 4)):
            return mix.Pair(name, line, f"{name} {line}", f"例句{line}", lengths)

        chat = row("cc0_chat_social_50k", 1)
        replay = row("cc0_chat_social_50k", 2)
        academic = row("cc0_en_zh_201k", 1)
        general = row("pd_balanced_100k", 1)
        main = [general, chat, replay, replay, academic]
        extra, first, second = row("daily", 1, (4, 3)), row("daily", 2), row("daily", 3)
        pools = {"daily": [extra, first, second]}
        matches, _ = mix.match_rows(main, pools, {"daily": (2, ("chat", "general"))})
        self.assertEqual(matches, [second, first, replay, replay, academic])
        self.assertEqual(main[1], chat)
        expanded = mix.expand_rows(matches, pools, random.Random(42))
        self.assertCountEqual(expanded, [replay, replay, academic, first, second, extra])
        with self.assertRaisesRegex(ValueError, "lacks 1"):
            mix.match_rows(main, pools, {"daily": (3, ("chat", "general", "academic"))})

    def test_filtering_and_traceability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            held = root / "valid.tsv"
            held.write_text("Test it.\t留出译文\n", encoding="utf-8")
            pools = mix.Pools(Tokenizer(), [held])
            legacy = root / "pd_balanced_100k.tsv"
            legacy.write_text(
                "Test it!\t别的译文\nAnother source\t留出译文。\n"
                "Hello!\t你好\nToo many CTC frames\t重复\n", encoding="utf-8",
            )
            self.assertEqual([r.line for r in pools.read(legacy)], [3])
            daily = root / "daily.tsv"
            daily.write_text(
                "hello\t您好\nRead the placeholder text.\t请看占位文本。\n"
                "This caption is very concise in Chinese.\t简洁。\n", encoding="utf-8",
            )
            rows = pools.read(daily)
            self.assertEqual([r.line for r in rows], [2, 3])
            report = mix.write_split(root / "test" / "stage2.tsv", rows)
            self.assertEqual(report["synthetic_tgt_tokens"], 8)
            self.assertEqual(report["synthetic_row_share"], 1.0)
            lineage = (root / "test" / "lineage.tsv").read_text(encoding="utf-8")
            self.assertEqual(lineage.splitlines()[1:], ["daily\t2\t3\t4", "daily\t3\t3\t4"])


if __name__ == "__main__":
    unittest.main()
