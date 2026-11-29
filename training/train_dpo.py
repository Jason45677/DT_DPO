# Preference-optimization training for DT-DPO and the baselines compared in the paper
# (DPO, DPOP, Cal-DPO and BPO), including the DT-DPO ablation variants.
#
# Derived from:
#   - BPO (https://github.com/sunlin-ai/BPO), Sun et al., 2025, arXiv:2506.03557.
#   - "RL with LLMs in 2025: DPO" by Philipp Schmid
#     (https://www.philschmid.de/rl-with-llms-in-2025-dpo), MIT License.
#   - Hugging Face TRL (https://github.com/huggingface/trl), Apache License 2.0.
# Modifications: the loss function was replaced by DPO, DPOP, Cal-DPO, BPO and DT-DPO
# (with the ablation switches of Section 4.2.5), and dataset formatters were added for
# the UltraFeedback and tourism preference data.
# See THIRD_PARTY_NOTICES.md at the repository root.

import os
import logging
from dataclasses import dataclass, field
from datetime import datetime

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOConfig, DPOTrainer, ModelConfig, TrlParser, get_peft_config

MATH_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
MATH_USER_SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."

SUPPORTED_LOSSES = ["DPO", "DPOP", "Cal-DPO", "BPO", "DT-DPO"]

# DPOP (Eq. 6): penalty strength lambda.
DPOP_LAMBDA = 50.0

# BPO (Eq. 7): weight alpha of rejected-response suppression.
BPO_ALPHA = 0.3


def strtobool(value: str) -> bool:
    return str(value).strip().lower() in ("y", "yes", "t", "true", "on", "1")


@dataclass
class ScriptArguments:
    dataset_id_or_path: str
    dataset_splits: str = "train"
    tokenizer_name_or_path: str = None


@dataclass
class DTDPOArguments:
    """Hyperparameters of DT-DPO (Eq. 9). The defaults reproduce the main results.

    The remaining fields select the ablation variants of Section 4.2.5 (Tables 8-11):
      dt_penalty="chosen"          BPO + chosen penalty only
      dt_penalty="rejected"        BPO + rejected penalty only
      dt_margin="relative"         Relative margin + penalty: r_w - r_l replaces the
                                   balanced min(r_w, -alpha * r_l), same hinge and penalties
      dt_target_mode="two-sided"   Two-sided fixed targets: penalty |.|^gamma on both
                                   sides of the same targets instead of max(0, .)^gamma
      dt_pos_target / dt_neg_target  threshold sensitivity (Table 11)
    """

    dt_lambda: float = field(default=0.9, metadata={"help": "Weight lambda of the dual-threshold penalty."})
    dt_alpha: float = field(default=0.3, metadata={"help": "Weight alpha of rejected-response suppression."})
    dt_pos_target: float = field(default=125.0, metadata={"help": "Threshold t_rw on the chosen log-likelihood ratio."})
    dt_neg_target: float = field(default=250.0, metadata={"help": "Threshold t_rl on the rejected log-likelihood ratio."})
    dt_gamma: float = field(default=1.1, metadata={"help": "Penalty shape gamma."})
    dt_penalty: str = field(default="both", metadata={"help": "Threshold penalties to apply: both | chosen | rejected."})
    dt_margin: str = field(default="balanced", metadata={"help": "balanced (min(r_w, -alpha * r_l)) | relative (r_w - r_l)."})
    dt_target_mode: str = field(
        default="one-sided", metadata={"help": "one-sided (max(0, .)^gamma) | two-sided (|.|^gamma)."}
    )

    def __post_init__(self):
        if self.dt_penalty not in ("both", "chosen", "rejected"):
            raise ValueError("dt_penalty must be 'both', 'chosen' or 'rejected'.")
        if self.dt_margin not in ("balanced", "relative"):
            raise ValueError("dt_margin must be 'balanced' or 'relative'.")
        if self.dt_target_mode not in ("one-sided", "two-sided"):
            raise ValueError("dt_target_mode must be 'one-sided' or 'two-sided'.")


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def get_checkpoint(training_args: DPOConfig):
    if os.path.isdir(training_args.output_dir):
        return get_last_checkpoint(training_args.output_dir)
    return None


class CustomDPOTrainer(DPOTrainer):
    def __init__(self, *args, dt_args: DTDPOArguments = None, **kwargs):
        self.dt_args = dt_args or DTDPOArguments()
        super().__init__(*args, **kwargs)

    def _dt_dpo_loss(self, chosen_logratios, rejected_logratios):
        a = self.dt_args

        if a.dt_margin == "relative":
            # Ablation "Relative margin + penalty": r_w - r_l (no alpha), same hinge.
            logits = self.beta * (chosen_logratios - rejected_logratios)
        else:
            # DT-DPO (Eq. 9): balanced margin min(r_w, -alpha * r_l).
            logits = self.beta * torch.min(chosen_logratios, -a.dt_alpha * rejected_logratios)
        losses = torch.relu(1 - logits)

        # Threshold violations: chosen log-ratio below t_rw, rejected log-ratio above -t_rl.
        chosen_gap = a.dt_pos_target - chosen_logratios
        rejected_gap = a.dt_neg_target + rejected_logratios

        def penalty(gap):
            if a.dt_target_mode == "two-sided":
                # Ablation "Two-sided fixed targets": deviations on either side are penalized.
                return gap.abs().pow(a.dt_gamma).mean()
            # One-sided penalty: zero once the threshold is satisfied (self-deactivation).
            return torch.relu(gap).pow(a.dt_gamma).mean()

        if a.dt_penalty in ("both", "chosen"):
            losses = losses + a.dt_lambda * penalty(chosen_gap)
        if a.dt_penalty in ("both", "rejected"):
            losses = losses + a.dt_lambda * penalty(rejected_gap)
        return losses

    def dpo_loss(
        self,
        chosen_logps: torch.FloatTensor,
        rejected_logps: torch.FloatTensor,
        ref_chosen_logps: torch.FloatTensor,
        ref_rejected_logps: torch.FloatTensor,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Compute the preference loss for a batch of policy and reference log-probabilities.

        Returns `(losses, chosen_rewards, rejected_rewards)`, each of shape `(batch_size,)`.
        """
        device = self.accelerator.device
        chosen_logps = chosen_logps.to(device)
        rejected_logps = rejected_logps.to(device)
        ref_chosen_logps = ref_chosen_logps.to(device)
        ref_rejected_logps = ref_rejected_logps.to(device)

        chosen_logratios = chosen_logps - ref_chosen_logps
        rejected_logratios = rejected_logps - ref_rejected_logps

        if self.loss_type == "DPO":
            losses = -F.logsigmoid(self.beta * (chosen_logratios - rejected_logratios))

        elif self.loss_type == "DPOP":
            losses = -F.logsigmoid(
                self.beta * (
                    chosen_logratios - rejected_logratios
                    - DPOP_LAMBDA * torch.relu(ref_chosen_logps - chosen_logps)
                )
            )

        elif self.loss_type == "Cal-DPO":
            dpo_term = -F.logsigmoid(chosen_logratios - rejected_logratios)
            cal_term = F.mse_loss(
                chosen_logratios, torch.tensor(1.0 / (2.0 * self.beta)).to(chosen_logratios)
            ) + F.mse_loss(rejected_logratios, torch.tensor(-1.0 / (2.0 * self.beta)).to(rejected_logratios))
            losses = dpo_term + 0.5 * cal_term

        elif self.loss_type == "BPO":
            logits = self.beta * torch.min(chosen_logratios, -BPO_ALPHA * rejected_logratios)
            losses = torch.relu(1 - logits)

        elif self.loss_type == "DT-DPO":
            losses = self._dt_dpo_loss(chosen_logratios, rejected_logratios)

        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}. Should be one of {SUPPORTED_LOSSES}")

        chosen_rewards = self.beta * chosen_logratios.detach()
        rejected_rewards = self.beta * rejected_logratios.detach()
        return losses, chosen_rewards, rejected_rewards


def build_formatter(dataset_id_or_path: str, tokenizer):
    def chat_triple(system: str, user: str, chosen: str, rejected: str) -> dict:
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False
        )
        chosen = tokenizer.apply_chat_template([{"role": "assistant", "content": chosen}], tokenize=False)
        rejected = tokenizer.apply_chat_template([{"role": "assistant", "content": rejected}], tokenize=False)
        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}

    def format_math(sample):
        return chat_triple(
            MATH_SYSTEM_PROMPT, str(sample["prompt"]) + MATH_USER_SUFFIX, sample["chosen"], sample["rejected"]
        )

    def format_plain(sample):
        return chat_triple("", str(sample["prompt"]), sample["chosen"], sample["rejected"])

    if "ultrafeedback" in dataset_id_or_path or "tourism" in dataset_id_or_path:
        return format_plain
    return format_math


def dpo_function(
    model_args: ModelConfig, script_args: ScriptArguments, training_args: DPOConfig, dt_args: DTDPOArguments
):
    if training_args.loss_type not in SUPPORTED_LOSSES:
        raise ValueError(f"Unknown loss type: {training_args.loss_type}. Should be one of {SUPPORTED_LOSSES}")
    logger.info(f"Model parameters {model_args}")
    logger.info(f"Training/evaluation parameters {training_args}")
    if training_args.loss_type == "DT-DPO":
        logger.info(f"DT-DPO parameters {dt_args}")

    if script_args.dataset_id_or_path.endswith((".json", ".jsonl")):
        train_dataset = load_dataset("json", data_files=script_args.dataset_id_or_path, split="train")
    else:
        train_dataset = load_dataset(script_args.dataset_id_or_path, split=script_args.dataset_splits)
    logger.info(f"Loaded dataset with {len(train_dataset)} samples and features: {train_dataset.features}")

    tokenizer = AutoTokenizer.from_pretrained(
        script_args.tokenizer_name_or_path or model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    format_fn = build_formatter(script_args.dataset_id_or_path, tokenizer)
    train_dataset = train_dataset.map(format_fn, remove_columns=train_dataset.column_names)
    train_dataset = train_dataset.select_columns(["prompt", "chosen", "rejected"])

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=(
            model_args.torch_dtype
            if model_args.torch_dtype in ["auto", None]
            else getattr(torch, model_args.torch_dtype)
        ),
        use_cache=not training_args.gradient_checkpointing,
        low_cpu_mem_usage=None if strtobool(os.environ.get("ACCELERATE_USE_DEEPSPEED", "false")) else True,
    )
    if model_args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=model_kwargs["torch_dtype"],
            bnb_4bit_quant_storage=model_kwargs["torch_dtype"],
        )
    peft_config = get_peft_config(model_args) if model_args.use_peft else None

    model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, **model_kwargs)
    model_ref = None
    if peft_config is None:
        model_ref = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, **model_kwargs)

    trainer = CustomDPOTrainer(
        model,
        ref_model=model_ref,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        dt_args=dt_args,
    )

    last_checkpoint = get_checkpoint(training_args)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming training at {last_checkpoint}.")

    logger.info(
        f"*** Starting training {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
        f"for {training_args.num_train_epochs} epochs ***"
    )
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("*** Save model ***")
    if trainer.is_fsdp_enabled and peft_config:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.model.config.use_cache = True
    trainer.save_model(training_args.output_dir)
    training_args.distributed_state.wait_for_everyone()
    tokenizer.save_pretrained(training_args.output_dir)
    logger.info(f"Model and tokenizer saved to {training_args.output_dir}")

    if trainer.accelerator.is_main_process:
        trainer.create_model_card({"tags": ["dpo", "dt-dpo", "preference-optimization"]})
    if training_args.push_to_hub is True:
        logger.info("Pushing to hub...")
        trainer.push_to_hub()

    logger.info("*** Training complete ***")


def main():
    parser = TrlParser((ModelConfig, ScriptArguments, DPOConfig, DTDPOArguments))
    for action in parser._actions:          # TRL restricts --loss_type to its built-in losses;
        if action.dest == "loss_type":      # allow DPO / DPOP / Cal-DPO / BPO / DT-DPO from the CLI.
            action.choices = None
    model_args, script_args, training_args, dt_args = parser.parse_args_and_config()
    set_seed(training_args.seed)
    dpo_function(model_args, script_args, training_args, dt_args)


if __name__ == "__main__":
    main()
