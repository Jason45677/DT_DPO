"""Merge a trained LoRA adapter into its base model and optionally upload it to the Hugging Face Hub."""

import argparse

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, help="LoRA adapter path or Hub repo id.")
    ap.add_argument("--base_model", required=True, help="Base model used for training (for the tokenizer).")
    ap.add_argument("--output_dir", required=True, help="Local directory for the merged model.")
    ap.add_argument("--push_to_hub", default=None, help="Optional Hub repo id to upload the merged model to.")
    ap.add_argument("--private", action="store_true", help="Create the Hub repo as private.")
    ap.add_argument("--device_map", default="cpu")
    return ap.parse_args()


def main():
    args = parse_args()

    print(f"Loading LoRA adapter: {args.adapter}")
    peft_model = AutoPeftModelForCausalLM.from_pretrained(
        args.adapter, dtype="auto", trust_remote_code=True, device_map=args.device_map
    )

    print("Merging LoRA weights...")
    merged_model = peft_model.merge_and_unload()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    merged_model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Merged model saved to {args.output_dir}")

    if args.push_to_hub:
        from huggingface_hub import HfApi, upload_folder

        HfApi().create_repo(repo_id=args.push_to_hub, private=args.private, exist_ok=True)
        upload_folder(
            repo_id=args.push_to_hub,
            folder_path=args.output_dir,
            commit_message="Upload merged model",
            repo_type="model",
        )
        print(f"Uploaded to {args.push_to_hub}")


if __name__ == "__main__":
    main()
