# Compare probe vs zero-shot baseline on the exact same rows.

import argparse
import json

from src.jev.metrics import summarize, format_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zero_shot_path', type=str, required=True)
    parser.add_argument('--probe_predictions', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    args = parser.parse_args()

    with open(args.zero_shot_path, 'r', encoding='utf-8') as f:
        zs = json.load(f)
    zs_records = zs['records']
    ids = {r['id'] for r in zs_records}

    probe_records = []
    with open(args.probe_predictions, 'r', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['id'] in ids:
                probe_records.append(r)

    zs_summary = summarize(zs_records)
    probe_summary = summarize(probe_records)
    out = {'rows': len(probe_records), 'zero_shot': zs_summary, 'probe': probe_summary}
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('=== zero-shot (same rows) ===')
    print(format_table(zs_summary))
    print('=== probe (same rows) ===')
    print(format_table(probe_summary))


if __name__ == '__main__':
    main()