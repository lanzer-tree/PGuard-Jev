# Fit per-kind temperature on the calibration split (NLL minimization),
# following Open-Jev's calibration protocol. Writes temperature.json.

import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize_scalar

from src.eval_jev import load_probe, run_inference


def _pad_matrix(rows, key, width):
    out = np.zeros((len(rows), width), dtype=np.float64)
    for i, r in enumerate(rows):
        v = r[key]
        out[i, :len(v)] = v
    return out


def fit_temperature(records):
    temps = {}
    kinds = sorted(set(r['kind_name'] for r in records))
    for kind in kinds + ['option']:
        rows = [r for r in records if r['kind_name'] == kind] if kind != 'option' else records
        if not rows:
            continue
        t = _pad_matrix(rows, 'target', 16)
        # recover logits up to a constant: log(p) (p already softmaxed at T=1);
        # zero-padded slots get log(1e-12), negligible mass after softmax
        logp = np.log(np.clip(_pad_matrix(rows, 'probs', 16), 1e-12, 1.0))

        def nll(temp):
            z = logp / temp
            z = z - z.max(axis=1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
            return float(-(t * lp).sum(axis=1).mean())

        res = minimize_scalar(nll, bounds=(0.05, 10.0), method='bounded')
        temps[kind] = float(res.x)
        print(f'{kind}: T={res.x:.4f} nll {nll(1.0):.5f} -> {res.fun:.5f}', flush=True)
    return temps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', type=str, required=True)
    parser.add_argument('--input_table', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--device', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    args = parser.parse_args()

    probe, tokenizer, cfg = load_probe(args.checkpoint_dir, args.device, args.model_path)
    records = run_inference(probe, tokenizer, cfg, args.input_table, args.batch_size,
                            args.device, {}, args.limit)
    temps = fit_temperature(records)
    os.makedirs(args.output_path, exist_ok=True)
    out = os.path.join(args.output_path, 'temperature.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(temps, f, ensure_ascii=False, indent=2)
    print(f'temperature saved to {out}', flush=True)


if __name__ == '__main__':
    main()