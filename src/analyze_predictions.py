# Per-source / per-kind breakdown of a predictions.jsonl file.

import argparse
import json
from collections import defaultdict

from src.jev.metrics import group_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--min_rows', type=int, required=True)
    args = parser.parse_args()

    groups = defaultdict(list)
    with open(args.predictions, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            src = r.get('source', r['id'].split('/')[0])
            groups[(src, r['kind_name'])].append(r)

    out = {}
    for (src, kind), rows in sorted(groups.items()):
        if len(rows) < args.min_rows:
            continue
        m = group_metrics(rows)
        out[f'{src} | {kind}'] = m

    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"{'source | kind':<70} {'rows':>6} {'hard_acc':>9} {'tv':>8}")
    for name, m in sorted(out.items(), key=lambda kv: kv[1].get('hard_acc', 0)):
        acc = f"{m['hard_acc']:.4f}" if 'hard_acc' in m else '-'
        print(f"{name:<70} {m['rows']:>6} {acc:>9} {m['tv']:>8.4f}")


if __name__ == '__main__':
    main()