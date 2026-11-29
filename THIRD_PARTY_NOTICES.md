# Third-Party Notices

This repository contains code derived from, and depends on, the third-party
projects listed below. Each derived file carries a header naming its source.
Full license texts are in [`LICENSES/`](LICENSES/).

## Code included or adapted in this repository

| File(s) | Source | License | Notes |
|---|---|---|---|
| `training/train_dpo.py` | [BPO](https://github.com/sunlin-ai/BPO) (Sun et al., 2025) | No license file published upstream | Training framework and balanced-margin objective. Loss function rewritten for DPO, DPOP, Cal-DPO, BPO and DT-DPO. |
| `training/train_dpo.py` | [deep-learning-pytorch-huggingface](https://github.com/philschmid/deep-learning-pytorch-huggingface), "RL with LLMs in 2025: DPO" (P. Schmid) | MIT | [`LICENSES/MIT-deep-learning-pytorch-huggingface.txt`](LICENSES/MIT-deep-learning-pytorch-huggingface.txt) |
| `training/train_dpo.py` | [TRL](https://github.com/huggingface/trl) (`DPOTrainer`) | Apache-2.0 | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt). Modified (see file header). |
| `eval_reasoning/main.py` | [Sober Reasoning](https://github.com/bethgelab/sober-reasoning) (Hochlehnert et al., 2025) | No license file published upstream | Reproduced unmodified apart from an attribution header. |
| `eval_reasoning/lighteval_tasks.py` | The HuggingFace Team, obtained via [Sober Reasoning](https://github.com/bethgelab/sober-reasoning) | Apache-2.0 | Original copyright header retained; modifications noted in the file. |

## Tools used (installed as dependencies, not vendored)

| Project | License |
|---|---|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (EleutherAI), commit `7ddb2b1e4bc819292ff56f334c572d1fc77dec28` | MIT — [`LICENSES/MIT-lm-evaluation-harness.txt`](LICENSES/MIT-lm-evaluation-harness.txt) |
| [LightEval](https://github.com/huggingface/lighteval) | MIT |
| [math-verify](https://github.com/huggingface/Math-Verify) | Apache-2.0 |
| [DeepEval](https://github.com/confident-ai/deepeval) (Confident AI) | Apache-2.0 |
| [TRL](https://github.com/huggingface/trl), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Datasets](https://github.com/huggingface/datasets) | Apache-2.0 |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | MIT |

## Models

| Model | Role in the paper | License |
|---|---|---|
| [Qwen/Qwen2.5-Math-7B](https://huggingface.co/Qwen/Qwen2.5-Math-7B) | Base model | Apache-2.0 |
| [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | Base model | Llama 3.2 Community License |
| [alignment-handbook/zephyr-7b-sft-full](https://huggingface.co/alignment-handbook/zephyr-7b-sft-full) | Base model | Apache-2.0 |
| [yentinglin/Llama-3-Taiwan-8B-Instruct](https://huggingface.co/yentinglin/Llama-3-Taiwan-8B-Instruct) | Tourism QA initial model | Meta Llama 3 Community License |
| [taide/Gemma-3-TAIDE-12b-Chat](https://huggingface.co/taide/Gemma-3-TAIDE-12b-Chat) | Tourism QA judge | See the model card (Gemma Terms of Use and TAIDE license terms) |

Models derived from Llama or Gemma base models are subject to the
corresponding license and acceptable use policy.

## Datasets

| Dataset | License |
|---|---|
| [Open-Reasoner-Zero/orz_math_57k_collection](https://huggingface.co/datasets/Open-Reasoner-Zero/orz_math_57k_collection) | MIT |
| [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) | MIT |
| [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [AMC23](https://huggingface.co/datasets/knoveleng/AMC-23), [Minerva Math](https://huggingface.co/datasets/knoveleng/Minerva-Math), [OlympiadBench](https://huggingface.co/datasets/knoveleng/OlympiadBench) | See each dataset card |
