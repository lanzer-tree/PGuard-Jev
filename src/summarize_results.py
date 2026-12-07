# Aggregate experiment / final-run results into a markdown summary.

import argparse
import json
import os


def load_eval(path):
    with open(os.path.join(path, 'metrics.json'), 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs_dir', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    args = parser.parse_args()

    lines = []
    for run in sorted(os.listdir(args.runs_dir)):
        run_dir = os.path.join(args.runs_dir, run)
        if not os.path.isdir(run_dir):
            continue
        lines.append(f'## {run}')
        for sub in sorted(os.listdir(run_dir)):
            mpath = os.path.join(run_dir, sub, 'metrics.json')
            if os.path.exists(mpath):
                with open(mpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                lines.append(f'### {sub} (temperature={data.get("temperature", {})})')
                for group, m in data['summary'].items():
                    if not m:
                        continue
                    acc = f"{m['hard_acc']:.4f}" if 'hard_acc' in m else '-'
                    lines.append(f"- {group}: rows={m['rows']} hard={m['hard_rows']} "
                                 f"hard_acc={acc} tv={m['tv']:.4f} brier={m['brier']:.4f} "
                                 f"nll={m['nll']:.4f}")
        lines.append('')
    text = '\n'.join(lines)
    with open(args.output_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()