#!/usr/bin/env python3
"""Build the controlled 380k Stage 2 mix; optionally replace repeated W2 rows with W3."""
import argparse
import json
import random
import re
from pathlib import Path

from rebuild_v2_two_stage import SRC, filter_leak, load_2col, load_eval_blacklist, norm_key, sample_n

MIX = {
    'chat_v2_1_spoken_10k': 18000,
    'chat_v2_wave1_10k': 15000,
    'cc0_chat_social_50k': 58200,
    'pan_pd_long_news_w2_17k': 30000,
    'pan_stage1_dict_sent_10k': 12800,
    'pd_balanced_100k': 99000,
    'train_97k_cleaned': 71000,
    'cc0_en_zh_201k': 76000,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--w3', type=Path, help='Additional English-Chinese TSV')
    parser.add_argument('--colloquial', action='store_true',
                        help='Replace repeated spoken and social pairs with the reviewed colloquial supplement')
    parser.add_argument('--held_out', type=Path, help='Additional TSV to exclude by normalized source')
    args = parser.parse_args()
    blocked = load_eval_blacklist()
    if args.held_out:
        blocked.update(norm_key(en) for en, _ in load_2col(args.held_out))
    rng = random.Random(42)
    rows = []
    mix = MIX.copy()
    chat_repeats = []
    for name, count in MIX.items():
        pool = filter_leak(load_2col(Path(SRC) / f'{name}.tsv'), blocked)
        if not pool:
            raise ValueError(f'Empty training pool: {name}')
        if args.colloquial and name.startswith(('chat_v2_', 'cc0_chat_')) and count > len(pool):
            # sample_n emits the entire pool before any repeats.
            chat_repeats.append((name, len(rows) + len(pool), count - len(pool)))
        if name == 'pan_pd_long_news_w2_17k':
            start = len(rows) + len(pool)
            repeats = max(0, count - len(pool))
        rows.extend(sample_n(pool, count, rng))

    if args.w3:
        # Preserve the other domains, their order and the final shuffle seed.
        w3_blocked = set(blocked)
        w3_blocked.update(norm_key(en) for en, _ in rows)
        with (Path(SRC).parent / 'train_v2_stage1_lex_warmup.tsv').open(encoding='utf-8') as f:
            w3_blocked.update(norm_key(line.partition('\t')[0]) for line in f)
        candidates = []
        for en, zh in load_2col(args.w3):
            en = re.sub(r'^\d+\s+min read\s*', '', en)
            zh = re.sub(r'^阅读约\s*\d+\s*分钟\s*', '', zh)
            key = norm_key(en)
            if key in w3_blocked or '占位文本' in zh or not re.search('[a-zA-Z]', en) or not re.search('[一-鿿]', zh):
                continue
            w3_blocked.add(key)
            candidates.append((en, zh))
        n = min(repeats, len(candidates))
        if not n:
            raise ValueError('No W3 replacements available')
        selected_w3 = random.Random(43).sample(candidates, n)
        rows[start:start + n] = selected_w3
        blocked.update(norm_key(en) for en, _ in selected_w3)
        mix['pan_pd_long_news_w2_17k'] -= n
        mix['w3'] = n
        print(f'W3: {n} replacements from {len(candidates)} eligible rows')

    if args.colloquial:
        path = Path(SRC).parent / 'parallel' / 'colloquial_en_zh.tsv'
        blocked.update(norm_key(en) for en, _ in rows)
        supplement = filter_leak(load_2col(path), blocked)
        capacity = sum(size for _, _, size in chat_repeats)
        if not supplement or len(supplement) > capacity:
            raise ValueError(f'Cannot replace {capacity} chat repeats with {len(supplement)} eligible pairs')
        offset = 0
        for name, first, size in reversed(chat_repeats):
            take = min(size, len(supplement) - offset)
            rows[first:first + take] = supplement[offset:offset + take]
            mix[name] -= take
            offset += take
            if offset == len(supplement):
                break
        mix['colloquial_en_zh'] = len(supplement)

    rng.shuffle(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'stage2.tsv').open('w', encoding='utf-8') as f:
        for en, zh in rows:
            f.write(f'{en}\t{zh}\n')
    (args.output_dir / 'mix.json').write_text(json.dumps(mix, indent=2), encoding='utf-8')
    print(f'{len(rows)} rows, {len(set(rows))} distinct pairs')


if __name__ == '__main__':
    main()
