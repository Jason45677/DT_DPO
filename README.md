# Dual-Target Anchored Direct Preference Optimization (DT-DPO)

Code for the paper **"Dual-Target Anchored Direct Preference Optimization"**
(*Symmetry*, MDPI).

DT-DPO couples the balanced preference objective of BPO with separate
thresholds on the log-likelihood ratios of chosen and rejected responses
(Eq. 9 of the paper).
The threshold penalties protect chosen responses from degradation
(Degraded Chosen Responses, DCR) and restrain increases in rejected rewards,
and they become inactive once their targets are satisfied.

This repository contains:

| Directory | Paper section | Content |
|---|---|---|
| [`training/`](training/) | 3, 4.1.1–4.1.3 | DT-DPO and the baselines DPO, DPOP, Cal-DPO and BPO |
| [`eval_reasoning/`](eval_reasoning/) | 4.1.4.1, 4.1.5, 4.2.1 | AIME2024, MATH500, AMC2023, Minerva Math, Olympiad Bench (Tables 1–3) |
| [`eval_general/`](eval_general/) | 4.1.4.2, 4.2.2 | MMLU-Pro, IFEval, BBH, Hendrycks_Math, GSM8K, ARC (Tables 4–6) |
| [`training/run_ablation.sh`](training/run_ablation.sh) | 4.2.1, 4.2.5, 4.2.6 | DPO+NLL (Table 1), ablations (Tables 8–11) and multiple seeds (Table 12) |
| [`analysis/`](analysis/) | 4.1.3.1, 4.2.4 | Generation entropy and response length (Table 7) and the MATH500 overlap check |
| [`eval_tourism/`](eval_tourism/) | 4.2.7 | Traditional Chinese tourism question answering judged with DeepEval (Table 13) |

## Requirements

- Linux, Python 3.12, NVIDIA GPU with CUDA 12.8
- Each directory pins its dependencies in `requirements.txt`. The components
  use different vLLM versions, so we recommend one virtual environment each:

```bash
python -m venv .venv-train && source .venv-train/bin/activate
pip install -r training/requirements.txt
```

Llama models are gated and require `huggingface-cli login`. Training logs to
Weights & Biases by default; set `report_to: none` in a config to disable it.

## 1. Training

Download the preference data from
[Google Drive](https://drive.google.com/drive/folders/1wudeiCg8Jysw12OHd8ubUw9bDHevm-SA?usp=drive_link)
and place the files in `training/data/` (see
[`training/data/README.md`](training/data/README.md)). The BPO math dataset can
also be regenerated from the orz_math_57k collection (Section 4.1.3.1):

```bash
cd training
# With 57K problems and 28K targets the sampling stride is 2, so start index 0
# covers even-indexed problems and start index 1 covers odd-indexed problems.
python build_math_preference_data.py --dataset_path orz_math_57k_collection.json \
  --start_index 0 --output_path data/bpo_math_preference_even.jsonl
python build_math_preference_data.py --dataset_path orz_math_57k_collection.json \
  --start_index 1 --output_path data/bpo_math_preference_odd.jsonl
python merge_preference_data.py \
  data/bpo_math_preference_even.jsonl data/bpo_math_preference_odd.jsonl \
  --output data/bpo_math_preference_28k.json --max_pairs 28000
```

Runs can be interrupted and resumed. The merge keeps one pair per problem
(`source_index`) and sorts the result by `source_index`.

Then train:

```bash
cd training
CUDA_VISIBLE_DEVICES=0 bash run_training.sh configs/bpo_math/qwen2.5-math-7b.yaml DT-DPO
```

The second argument selects the objective: `DPO`, `DPOP`, `Cal-DPO`, `BPO`
or `DT-DPO`. Configurations are provided for the three base models
(Qwen2.5-Math-7B-Base, Llama-3.2-3B-Instruct and Zephyr-7b-sft-full) on the
BPO dataset (`configs/bpo_math/`) and the Cal-DPO dataset, built from
UltraFeedback Binarized (`configs/ultrafeedback/`), plus the tourism setting
(`configs/tourism/`). Hyperparameters of every method are listed in Table A1 of the paper.

| Hyperparameter | Default Value |
|---|---|
| Precision | bfloat16 (4-bit NF4 base weights) |
| LoRA rank / alpha | 16 / 16 |
| Epochs | 2 |
| Learning rate | 5e-6 (constant, 3% warm-up) |
| Effective batch size | 8 (1 × 8 gradient accumulation) |
| Maximum sequence length | 2048 |
| Seed | 42 |
| β | 0.1 |
| α (BPO, DT-DPO) | 0.3 |
| λ (DPOP) | 50 |
| λ (DT-DPO) | 0.9 |
| γ (DT-DPO) | 1.1 |
| t<sub>rw</sub> / t<sub>rl</sub> (DT-DPO) | 125 / 250 |

The DT-DPO hyperparameters can also be set from the command line
(`--dt_lambda`, `--dt_alpha`, `--dt_pos_target`, `--dt_neg_target`, `--dt_gamma`).

### Ablation study, DPO+NLL and multiple seeds

```bash
cd training
CUDA_VISIBLE_DEVICES=0 bash run_ablation.sh <variant> [config.yaml]
```

The default config is `configs/bpo_math/qwen2.5-math-7b.yaml` (Qwen2.5-Math-7B-Base, BPO dataset).

| Variant | Paper | Description | Arguments passed to `train_dpo.py` |
|---|---|---|---|
| `chosen-penalty-only` | Tables 8–10 | BPO + chosen penalty only | `--dt_penalty chosen` |
| `rejected-penalty-only` | Table 8 | BPO + rejected penalty only | `--dt_penalty rejected` |
| `relative-margin` | Table 8 | Relative margin + penalty: r<sub>w</sub> − r<sub>l</sub> instead of the balanced min(·), same hinge and threshold penalties | `--dt_margin relative` |
| `two-sided-fixed-targets` | Table 8 | Two-sided fixed targets: penalty \|·\|<sup>γ</sup> toward the same targets instead of max(0, ·)<sup>γ</sup> | `--dt_target_mode two-sided` |
| `thresholds` | Table 11 | (t<sub>rw</sub>, t<sub>rl</sub>) = (100, 250), (166, 250), (125, 225), (125, 300) | `--dt_pos_target … --dt_neg_target …` |
| `dpo-nll` | Table 1 | DPO+NLL: DPO with an NLL term on chosen responses | `--loss_type DPO --rpo_alpha 1.0` |
| `seeds` | Table 12 | DT-DPO and BPO with seeds 0 and 1 (main runs use seed 42) | `--seed 0`, `--seed 1` |
| `all` | | Runs every variant above | |

Tables 9 and 10 compare BPO + chosen penalty only with DT-DPO on all six
model–dataset configurations:

```bash
for cfg in configs/bpo_math/*.yaml configs/ultrafeedback/*.yaml; do
  bash run_ablation.sh chosen-penalty-only "${cfg}"
done
```

Merge the LoRA adapter before evaluation:

```bash
python merge_lora.py --adapter runs/bpo_math-qwen2.5-math-7b-DT-DPO-lora \
  --base_model Qwen/Qwen2.5-Math-7B --output_dir merged/qwen2.5-math-7b-dt-dpo
```

## 2. Mathematical reasoning (Tables 1–3, 8, 9, 11, 12)

Built on the *A Sober Look at Language Model Reasoning* framework.

```bash
cd eval_reasoning
pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 bash run_math_eval.sh <model_id_or_path> bpo
CUDA_VISIBLE_DEVICES=0 bash run_math_eval.sh <model_id_or_path> sober
```

The second argument selects the BPO prompt or the *A Sober Look at Language Model Reasoning* prompt (Section 4.1.4.1).
Decoding: temperature 0, top-p 1, seed 0, `max_new_tokens` 2048, chat template enabled.

## 3. General capability and instruction following (Tables 4–6, 10)

```bash
cd eval_general
pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 bash run_lm_eval.sh <model_id_or_path>
```

Uses lm-evaluation-harness pinned to commit
`7ddb2b1e4bc819292ff56f334c572d1fc77dec28` (v0.4.9.1).

Metrics reported in Tables 4–6 (from the harness `results_*.json`):

| Benchmark | Task | Metric |
|---|---|---|
| MMLU-Pro | `mmlu_pro` | `exact_match,custom-extract` |
| IFEval | `ifeval` | `inst_level_loose_acc,none` |
| BBH | `bbh` | `exact_match,get-answer` |
| Hendrycks_Math | `hendrycks_math` | `exact_match,none` |
| GSM8K | `gsm8k` | `exact_match,flexible-extract` |
| ARC | `arc_challenge` | `acc,none` |

## 4. Traditional Chinese tourism question answering (Table 13)

The tourism models start from `yentinglin/Llama-3-Taiwan-8B-Instruct`, are first
adapted with supervised fine-tuning, and are then trained with each preference
optimization method using `configs/tourism/dt-dpo.yaml` (set `model_name_or_path`
to the SFT checkpoint). Responses are judged by `taide/Gemma-3-TAIDE-12b-Chat` with a DeepEval
custom metric that scores conversational, tourism-oriented style
(pass threshold 0.7). The judge prompt is in Traditional Chinese.

```bash
cd eval_tourism
pip install -r requirements.txt
bash serve_judge.sh &
bash run_eval.sh <responses.json>
```

`<responses.json>` is a JSON list of `{"input": question, "actual_output": answer}`.
The tourism QA dataset (`tourism_dataset.json`) can be downloaded from
[Google Drive](https://drive.google.com/drive/folders/1wudeiCg8Jysw12OHd8ubUw9bDHevm-SA?usp=drive_link).

## 5. Analysis

```bash
cd analysis
pip install -r requirements.txt
```

**Generation entropy and response length (Table 7).** Computed from the generations saved during the
math evaluation (section 2), so accuracy, length and entropy come from the same
outputs. Each prompt and its generation are passed through the model once
(teacher forcing) to obtain the mean token-level entropy.

```bash
python length_entropy.py \
  --method DPO    ../eval_reasoning/outputs/bpo/details/<dpo_model>    <dpo_model> \
  --method DT-DPO ../eval_reasoning/outputs/bpo/details/<dt_dpo_model> <dt_dpo_model>
python entropy_untruncated.py per_question_entropy_length.tsv --baseline DPO --target DT-DPO
```

`length_entropy.py` reports entropy, mean / median / quartile lengths and the
number of truncated generations per benchmark, plus paired per-question
differences with bootstrap 95% confidence intervals. `entropy_untruncated.py`
repeats the entropy comparison on questions that neither model truncated.

**MATH500 overlap check (Section 4.1.3.1).** Counts normalized exact matches between the
training prompts and the 500 MATH500 problems:

```bash
python check_math500_overlap.py ../training/data/bpo_math_preference_28k.json
```

## Citation

```bibtex
@article{tsai2026dtdpo,
  title   = {Dual-Target Anchored Direct Preference Optimization},
  author  = {Tsai, Chun-Yi and Huang, Po-Wen and Chang, Tien-Lin and Yeh, Kai-Yu and Tseng, Hung-Yi},
  journal = {Symmetry},
  year    = {2026}
}
```

This work builds on the following; please cite them as well:

```bibtex
@misc{sun2025bpo,
  title         = {BPO: Revisiting Preference Modeling in Direct Preference Optimization},
  author        = {Lin Sun and Chuang Liu and Peng Liu and Bingyang Li and Weijia Lu and Ning Wu},
  year          = {2025},
  eprint        = {2506.03557},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}

@inproceedings{hochlehnert2025soberreasoning,
  title     = {A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility},
  author    = {Andreas Hochlehnert and Hardik Bhatnagar and Vishaal Udandarao and Samuel Albanie and Ameya Prabhu and Matthias Bethge},
  booktitle = {Second Conference on Language Modeling},
  year      = {2025},
  url       = {https://openreview.net/forum?id=90UrTTxp5O}
}

@software{lm_eval_harness,
  author    = {Sutawika, Lintang and Schoelkopf, Hailey and Gao, Leo and Abbasi, Baber and Biderman, Stella and Tow, Jonathan and others},
  title     = {EleutherAI/lm-evaluation-harness},
  version   = {0.4.9},
  publisher = {Zenodo},
  year      = {2025},
  doi       = {10.5281/zenodo.15699229}
}
```

## License

Original code is released under the [MIT License](LICENSE). Files derived from
third-party projects keep their original licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Use of the models is subject
to their respective licenses.
