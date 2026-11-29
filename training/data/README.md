# Training data

| File | Paper section | Description |
|---|---|---|
| `bpo_math_preference_28k.json` | 4.1.3.1 BPO Dataset | ~28K math preference pairs built from [Open-Reasoner-Zero/orz_math_57k_collection](https://huggingface.co/datasets/Open-Reasoner-Zero/orz_math_57k_collection) (MIT) with Qwen2.5-Math-7B-Base (up to 8 samples per prompt; correct vs. incorrect answers). |
| `ultrafeedback_data_cleaned.json` | 4.1.3.2 Cal-DPO Dataset | UltraFeedback Binarized preference pairs derived from [openbmb/UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback) (MIT). |
| `tourism_dataset.json` | 4.2.7 Traditional Chinese Tourism Question Answering | Compiled by the authors. |

The math preference pairs can be regenerated with
[`../build_math_preference_data.py`](../build_math_preference_data.py)
(Qwen2.5-Math-7B-Base, temperature 0.7, top-p 0.9, up to 8 samples per problem;
answers verified symbolically with SymPy), run once for even-indexed and once
for odd-indexed problems, and combined with
[`../merge_preference_data.py`](../merge_preference_data.py) (one pair per
`source_index`, sorted by `source_index`). `train_dpo.py` reads both the merged
`.json` and individual `.jsonl` files. Because sampling is stochastic, a rerun
produces a different set of pairs; use the released file to reproduce the
paper's results exactly.

All three files can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1wudeiCg8Jysw12OHd8ubUw9bDHevm-SA?usp=drive_link).
They are not stored in this repository because of GitHub's 100 MB file size limit.

All files are JSON arrays of objects with string fields `prompt`, `chosen` and `rejected`.
