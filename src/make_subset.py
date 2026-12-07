# Stratified subset of a prepared jsonl (by kind_name + source), for fast
# design-comparison experiments.

import argparse
import json
import random
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_table', type=str, required=True)
    parser.add_argument('--output_table', type=str, required=True)
    parser.add_argument('--rows', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()

    groups = defaultdict(list)
    with open(args.input_table, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            groups[(item['kind_name'], item['source'])].append(line)

    total = sum(len(v) for v in groups.values())
    rng = random.Random(args.seed)
    selected = []
    for key in sorted(groups.keys()):
        lines = groups[key]
        quota = max(1, round(args.rows * len(lines) / total))
        quota = min(quota, len(lines))
        selected.extend(rng.sample(lines, quota))
    rng.shuffle(selected)
    with open(args.output_table, 'w', encoding='utf-8') as f:
        f.writelines(selected)
    print(f'selected {len(selected)} rows from {total} ({len(groups)} strata) -> {args.output_table}')


if __name__ == '__main__':
    main()