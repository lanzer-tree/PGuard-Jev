# PGuard-Jev: Dynamic option decision-making based on probe technology

A Jev-style decision probe built on the **[PGuard](https://github.com/Alibaba-AAIG/PGuard)** feature-extraction architecture:
a frozen LLM backbone produces per-layer hidden states; a trainable probe head
(gated layer selection + multi-scale causal EMA + attention fusion) reads out
**probabilities over candidate options** directly — no autoregressive generation, no output parsing.

Given a context (`state`), a question, and a list of options, the model predicts a distribution
over the options. Three task types from the [Open-Jev](https://huggingface.co/datasets/ZefanCai/Open-Jev-v1.1)
dataset are handled uniformly: **choice** (pick one), **noul** (yes/no), **score** (ordinal scale).

- Backbone: **Qwen/Qwen3.5-4B** (frozen, feature extractor only)
- Probe head: **86M trainable parameters** (1.9% of the full model)
- Training data: **ZefanCai/Open-Jev-v1.1** (147,139 training rows)
- Hardware: a single NVIDIA H20 (96GB+ recommended; peak usage ~123GB at batch 32 / 2048 tokens)

This is an independent probe implementation inspired by PGuard and Open-Jev. It is **not** the
official Open-Jev model (which adapts the backbone with LoRA); the backbone here stays frozen.

## Results

Temperature-calibrated (T=1.037 fitted on the calibration split). `hard_acc` = argmax accuracy
on rows with one-hot targets; soft-target rows (~0.7%) are included in the probability metrics.

| Split | Rows | Overall hard_acc | choice | noul | score | score MAE (norm) | ECE | TV |
|---|---|---|---|---|---|---|---|---|
| validation | 25,413 | **0.7712** | 0.6732 | 0.9082 | 0.6131 | 0.218 | 0.0084 | 0.295 |
| test | 43,125 | **0.8020** (34,277/42,738) | 0.7216 | 0.9005 | 0.6746 | 0.222 | 0.0076 | 0.263 |
| ood | 84,267 | **0.8017** (67,238/83,867) | 0.7211 | 0.8776 | 0.6514 | 0.256 | 0.0235 | 0.245 |

OOD matches test almost exactly — the probe generalizes to unseen task families.

**vs. the frozen backbone's own zero-shot generation** (same 300 validation rows,
the backbone answers with an option number):

| Model | Overall hard_acc | choice | noul | score | NLL | ECE |
|---|---|---|---|---|---|---|
| Qwen3.5-4B zero-shot | 0.6162 | 0.4944 | 0.8396 | 0.4615 | 10.68 | 0.384 |
| This probe (same frozen backbone) | **0.7542** | 0.6404 | 0.9340 | 0.8462 | **0.66** | **0.046** |

The probe beats zero-shot by ~14 points, is far better calibrated, and needs a single forward pass.

## Architecture

Feature extraction follows the PGuard `ema` architecture unchanged (see `src/pguard/`);
only the task heads and the loss are new:

```
chat-rendered prompt with per-option markers
  -> frozen Qwen3.5-4B (inner transformer; lm_head skipped)
  -> 31 layers of hidden states (B, L=31, S, H=2560)
  -> gate-first top-3 layer selection (gate_norm + linear scorer, Gumbel noise in training)
  -> 4-scale causal EMA (effective lengths 200/150/100/50, consumes every real token)
  -> 1-layer causal BERT attention fusion (long-scale EMA -> short-scale EMA -> current token)
  -> LayerNorm -> input_proj (2560->768) -> adapter FFN
  -> shared binary head (768->768->2), read out at each option's marker positions
  -> listwise softmax over option scores -> probability distribution over options
```

- Loss: listwise soft cross-entropy `-sum_i target_i * log softmax(score)_i` (supports soft labels).
- Marker sight: 16 tokens to the left of each marker; overlap resolution `front`.
- Option count cap: 16 (the dataset maximum). Invalid slots are masked to `-inf`.

**Engineering notes (architecture math unchanged):**
- The original per-token EMA Python loop is replaced by a chunked parallel scan
  (`src/pguard/ema_fast.py`, chunk=256), verified against the loop to ~1e-6 max error.
  EMA inputs come from the frozen backbone (no gradients), so it is a forward-only kernel.
- `flash-linear-attention` accelerates Qwen3.5's 24 linear-attention layers (~2x throughput).
  `flash-attn` is used for the 8 full-attention layers, with an sdpa fallback if unavailable.
- Batches are length-bucketed (sorted within shuffled mega-batches) to minimize padding.

## Installation

Python >= 3.10, a CUDA GPU (Hopper recommended), and:

```bash
pip install -r requirements.txt
```

Tested combination: torch 2.10.0+cu131, transformers 5.5.4 (requirements allow >=5.6.2,
the floor declared by fla 0.6.1), datasets 4.2.0, flash-linear-attention 0.6.1, flash-attn 2.8.4.

## Data

Download the backbone and the dataset (Hugging Face; ModelScope fallback for the model).
If you are behind a firewall, set `HF_ENDPOINT=https://hf-mirror.com` or download manually
into the same directories.

```bash
python scripts/download_model.py Qwen/Qwen3.5-4B models/Qwen3.5-4B
python scripts/download_dataset.py ZefanCai/Open-Jev-v1.1 data/Open-Jev-v1.1
```

Each dataset row contains `state_json` (structured context), `question`, `options` (2-16 candidates),
`target` (a soft distribution over options) and `kind` (choice/noul/score).

| Split | Rows | choice | noul | score | Mean tokens |
|---|---|---|---|---|---|
| train | 147,139 | 110,271 | 25,434 | 11,434 | 376 |
| calibration | 26,675 | 12,743 | 11,151 | 2,781 | 588 |
| validation | 25,413 | 11,798 | 11,133 | 2,482 | 528 |
| test | 43,125 | 18,404 | 20,358 | 4,363 | 583 |
| ood | 84,267 | 30,391 | 46,486 | 7,390 | 666 |

Render rows into marker prompts (both probe designs):

```bash
bash scripts/prepare_data.sh
```

Rendering format (single user message, chat template, `add_generation_prompt=False`):

```
{state JSON, indent=1}

Question: {question}

Options:
1. {option_1}<MARKER###1>
2. {option_2}<MARKER###2>
...
K. {option_K}<MARKER###K>
```

`max_length=2048`: zero training rows truncated; only 65 OOD rows (0.08%) get their state
truncated from the front — question/options/markers are always preserved.
The OOD split contains 6/8-point score scales (training max is 5), which tests slot generalization.

Dataset licensing follows the upstream release (WANLI rows CC BY 4.0, generated records CC0;
see the [dataset card](https://huggingface.co/datasets/ZefanCai/Open-Jev-v1.1)).

## Training

All scripts run from the repo root, use one GPU (`CUDA_VISIBLE_DEVICES`, default 0),
and accept env overrides `MODEL_PATH`, `PREPARED_DIR`, `RUNS_DIR`, `PYTHON`.

```bash
# Design-comparison experiments (stratified 30k subset, 1 epoch each, ~30 min each)
bash scripts/train_slot_subset.sh      # design A: kind-specific slot heads
bash scripts/train_option_subset.sh    # design B: per-option markers + shared binary head

# Full training of the final model (design B, 147k rows, 2 epochs, ~3.7 h on one H20)
bash scripts/train_full_option.sh
```

Final-model configuration: AdamW lr 5e-5, 5% warmup + linear decay, weight decay 0.01
(no decay for bias/LayerNorm), grad clip 1.0, batch 32, dropout 0.1 (stable),
backbone bf16, head fp32. Checkpoints are selected every 1000 steps on a 6k validation
subset; the best checkpoint (step 8000, val hard_acc 0.7752) is saved under `runs/option_full/best/`.

### Head design experiment

Two designs were compared on the same 30k subset (1 epoch, 6k validation subset):

| Design | Readout | choice | noul | score | Overall | TV | NLL |
|---|---|---|---|---|---|---|---|
| A `slot`: choice/noul/score heads over option slots (16/2/8 classes), one marker after the option list | global summary -> slot index | 0.3873 | 0.7656 | 0.4171 | 0.5577 | 0.541 | 0.972 |
| B `option`: one marker per option + shared binary head, listwise normalization | option-local semantics | **0.6050** | **0.8531** | **0.5026** | **0.7047** | **0.380** | **0.682** |

Design B wins across the board (+14.7 overall) and is the final model. Interpretation:
the frozen backbone's local representation at an option's own text position already encodes
that option's semantics, so the probe only has to judge "is this option supported"; design A
additionally requires counting/enumerating slot indices from a global summary. Design B also
handles dynamic option counts naturally via PGuard's multi-marker mechanism.

## Evaluation

```bash
# temperature calibration + test/ood/validation evaluation
bash scripts/eval_final.sh runs/option_full/best data/jev_prepared/option runs/option_full_results

# zero-shot backbone baseline (300 validation rows) + same-row comparison
bash scripts/zero_shot_baseline.sh
python -m src.compare_zero_shot \
    --zero_shot_path runs/zero_shot_baseline_300.json \
    --probe_predictions runs/option_full_results/validation/predictions.jsonl \
    --output_path runs/option_full_results/zero_shot_comparison.json

# per-task-family breakdown
python -m src.analyze_predictions \
    --predictions runs/option_full_results/test/predictions.jsonl \
    --output_path runs/option_full_results/test/per_source.json \
    --min_rows 30
```

### Using the released probe weights

Pre-trained head weights and all evaluation artifacts are in [`output/jev_probe_option_full/`](output/jev_probe_option_full/).
`jev_config.json` records the backbone as the public HF id `Qwen/Qwen3.5-4B`; pass
`--model_path <local backbone dir>` to use a local copy (or edit the config).

```bash
python -m src.eval_jev \
    --checkpoint_dir output/jev_probe_option_full \
    --input_table data/jev_prepared/option/test.jsonl \
    --output_path my_eval \
    --batch_size 48 \
    --limit 0 \
    --temperature_path output/jev_probe_option_full/temperature.json \
    --device cuda:0 \
    --model_path models/Qwen3.5-4B
```

To score new data, render it first with `src/prepare_jev_data.py` (same marker format),
then run `src/eval_jev.py`. Predictions are per-row option probabilities (`predictions.jsonl`).

## Fine-grained results

**By task family (test hard_acc, extremes):**

| Strong | acc | Weak | acc |
|---|---|---|---|
| customer-control choice/noul | 1.000 | outage_compensation choice | 0.306 |
| mailroom noul / choice | 0.991 / 0.986 | games/pit_stop choice | 0.313 |
| security_incidents noul | 0.962 | rubric_judge/balanced_tradeoff choice | 0.319 |
| entity-alignment noul | 0.952 | drone choice | 0.337 |
| amount-extraction choice | 0.937 | vizdoom choice | 0.402 |
| WANLI choice (NLI) | 0.706 | snake / tic_tac_toe choice | 0.460 / 0.461 |

Pattern: **perception/extraction/alignment tasks are near-saturated; multi-hop rule reasoning
and game decisions are weak** — a frozen backbone's representations do not contain fully computed
reasoning results, and the probe can only read what is already there. The official Open-Jev
models adapt the backbone with LoRA and are stronger on these families.

**OOD score-scale generalization** (training only sees 3-5 point scales):

| Options | 3 | 4 | 5 | 6 (unseen) | 8 (unseen) |
|---|---|---|---|---|---|
| hard_acc | 0.662 | 0.764 | 0.590 | 0.333 | 0.200 |

Extrapolation to unseen scale sizes is limited; the overall OOD score accuracy (0.651)
is dominated by seen sizes.

## Deliverables

```
output/jev_probe_option_full/
├── pytorch_model.bin              # probe head weights (86M params, fp32, 344MB)
├── jev_config.json                # everything needed to rebuild the probe
├── temperature.json               # calibration temperature
├── validation/ test/ ood/         # metrics.json + predictions.jsonl (per-row probs) + per_source.json
├── zero_shot_baseline_300.json    # backbone zero-shot baseline (300 rows)
├── zero_shot_comparison.json      # same-row comparison
├── design_comparison/             # design A/B subset experiment tables
└── train_metric.log               # training loss / periodic eval curve
```

## Repository layout

```
src/pguard/        # PGuard (PlugGuard) EMA architecture, adapted imports + fast chunked EMA
  modeling_ema.py  # PluginGuard: gate-first top-3 + EMA fusion + adapter + classification heads
  ema_fast.py      # chunked causal EMA (mathematically equivalent, numerically verified)
  wrapper.py / template_utils.py / head_utils.py / outputs.py
src/jev/           # Jev probe: rendering / data / heads & losses / metrics
src/train_jev.py   # training entry (single-node DDP)
src/eval_jev.py    # evaluation entry
src/calibrate_jev.py / src/compare_zero_shot.py / src/analyze_predictions.py
src/prepare_jev_data.py / src/make_subset.py / src/zero_shot_baseline.py
scripts/           # launch scripts (all arguments explicit)
```

## Limitations and future work

1. **Frozen-backbone reasoning ceiling**: multi-hop rule / game-decision families sit at 0.31-0.46.
   LoRA-adapting the backbone (departing from the frozen PGuard design) would likely help substantially.
2. **Weak extrapolation to unseen scale sizes** (6/8-option score: 0.20-0.33). Injecting option
   indices explicitly into the head (slot embeddings) or curriculum training over scale sizes may help.
3. Design A was only explored on a 1-epoch subset; longer training might narrow the gap, but the
   semantic-grounding advantage of position-local readout is expected to remain.
4. The evaluation protocol follows Open-Jev's internal evaluation (hard_acc on one-hot rows only,
   soft targets in probability metrics, temperature fitted on calibration), but the prompt rendering
   differs from the official one — numbers are not directly comparable to official LoRA models.

## Acknowledgments

- [PGuard](https://github.com/Alibaba-AAIG/PGuard) — the frozen-backbone guardrail architecture this probe builds on.
- [Open-Jev](https://github.com/Zefan-Cai/Open-Jev) (ZefanCai) — the decision dataset and evaluation protocol.
- [Qwen](https://huggingface.co/Qwen) — the Qwen3.5-4B backbone.

## Citation

```
@article{lin2026pguardnativestreamingplugin,
      title={PGuard: A Native, Streaming, and Plug-in Guardrail for Multimodal Large Language Models}, 
      author={Junyu Lin and Mengjie Wu and Yonghao Dong and Yuchuan Fu and Jinfeng Li and Xiaodan Li and Xiaohan Yuan and Yicheng Liu and Yuefeng Chen and Hui Xue and Jingyi Wang and Yitong Yang and Jiyuan Fu and Qiang He},
      year={2026},
      eprint={2611.02791},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.02791}, 
}
```

