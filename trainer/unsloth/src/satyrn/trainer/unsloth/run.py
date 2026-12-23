"""Entry point for the satyrn-unsloth trainer CLI."""

from __future__ import annotations

import json
import logging
import shutil
import signal
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import hydra
import mlflow
from datasets import Dataset
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from satyrn.trainer.unsloth.config import (
    ExperimentConfig,
    StageName,
    calculate_eval_steps,
    log_config,
    should_evaluate,
    validate_config,
)
from satyrn.trainer.unsloth.dataset_packing import pack_documents
from satyrn.trainer.unsloth.eval.inspect_runner import log_eval_metrics, run_eval_suite
from satyrn.trainer.unsloth.eval.qa import run_eval_qa
from satyrn.trainer.unsloth.hub import upload_to_hub
from satyrn.trainer.unsloth.log_capture import tee_output
from satyrn.trainer.unsloth.rl.grpo import prepare_rl
from satyrn.trainer.unsloth.secrets import load_secrets
from satyrn.trainer.unsloth.subprocess_runner import run_context, subprocess_run
from satyrn.trainer.unsloth.tracking import log_code_version, log_dataset_params, log_model_params, log_run_params

if TYPE_CHECKING:
    from hydra.conf import HydraConf
    from torch.nn import Module
    from transformers import PreTrainedTokenizerBase, ProcessorMixin, Trainer

logger = logging.getLogger(__name__)
logging.getLogger("satyrn").setLevel(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

CONFIG_DIR = str(Path(__file__).resolve().parents[4] / "configs")


def unsloth_init() -> None:
    """Initialize unsloth and patch the training libraries."""
    global FastModel, FastVisionModel, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer, torch, train_on_responses_only

    # Unsloth must be imported first to patch transformers, accelerate, etc.
    from unsloth import FastModel, FastVisionModel  # noqa: I001
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    # In notebooks, NotebookProgressCallback logs loss to an IPython handle we cannot capture in the logs
    import transformers.trainer
    from transformers.trainer_callback import ProgressCallback

    transformers.trainer.DEFAULT_PROGRESS_CALLBACK = ProgressCallback


def read_rows(paths: str | list[str]) -> list[dict]:
    """Read the rows of one or more JSONL files."""
    if isinstance(paths, str):
        paths = [paths]

    rows = []
    for path in paths:
        with Path(path).open() as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def load_dataset(paths: str | list[str]) -> Dataset:
    """Read one or more JSONL files into a single dataset."""
    return Dataset.from_list(read_rows(paths))


def render_conversations_into_text_field(
    rows: list[dict], tokenizer: PreTrainedTokenizerBase, enable_thinking: bool
) -> Dataset:
    """Render each prompt+completion row into the text column the trainer tokenizes."""

    def render(row: dict) -> str:
        completion = [dict(message) for message in row["completion"]]
        if not enable_thinking:
            for message in completion:
                message.pop("reasoning_content", None)
        elif "trace" in row:
            completion[0]["reasoning_content"] = row["trace"]
        return tokenizer.apply_chat_template(row["prompt"] + completion, tools=row.get("tools"), tokenize=False)

    return Dataset.from_list([{"text": render(row)} for row in rows])


def build_trainer(
    name: StageName,
    model: Module,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    cfg: ExperimentConfig,
    packing: bool = False,
    packing_strategy: str = "bfd",  # best-fit, decreasing document size order; truncates over max_length
) -> SFTTrainer:
    """Split the dataset and build the trainer for one stage."""
    stage = getattr(cfg, name)
    split = dataset.train_test_split(test_size=cfg.eval_ratio, seed=42)
    train_dataset, eval_dataset = split["train"], split["test"]

    eval_steps = stage.eval_steps
    if eval_steps is None:
        eval_steps = calculate_eval_steps(len(train_dataset), stage, cfg.max_steps)
        logger.info("Resolved %s eval_steps=%d", name, eval_steps)

    checkpoint_steps = stage.checkpoint_steps or eval_steps
    checkpoint_dir = cfg.output_dir / "checkpoints" / name

    training_args = SFTConfig(
        output_dir=str(checkpoint_dir),
        save_steps=checkpoint_steps,
        per_device_train_batch_size=stage.batch_size,
        per_device_eval_batch_size=stage.eval_batch_size,
        gradient_accumulation_steps=stage.gradient_accumulation_steps,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        report_to="mlflow",
        max_length=stage.seq_len,
        num_train_epochs=stage.num_train_epochs,
        max_steps=cfg.max_steps,
        learning_rate=stage.learning_rate,
        shuffle_dataset=True,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim=cfg.optim,
        warmup_steps=cfg.warmup_steps,
        weight_decay=cfg.weight_decay,
        packing=packing,
        packing_strategy=packing_strategy,
        dataset_text_field="text",
        seed=cfg.rng_seed,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )

    return trainer


def evaluate_model(
    stage_name: StageName, model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig
) -> None:
    """Run every eval against the model as it stands after stage_name."""
    from peft.helpers import rescale_adapter_scale

    with rescale_adapter_scale(model, config.model.peft.adapter_scale):
        run_eval_qa(stage_name, model, tokenizer)
        logs = run_eval_suite(model, tokenizer, {"stage": stage_name}, config.output_dir / "evals")
    log_eval_metrics(logs, step=get_args(StageName).index(stage_name))


def load_adapter_weights(model: Module, checkpoint_dir: str) -> None:
    """Load the LoRA adapter weights saved in checkpoint_dir into model."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_weights_path = Path(checkpoint_dir) / "adapter_model.safetensors"
    logger.info("Loading adapter weights from %s", adapter_weights_path)
    set_peft_model_state_dict(model, load_file(adapter_weights_path))


def latest_checkpoint(directory: Path) -> Path:
    """Return the checkpoint of the last training step in directory."""
    checkpoints = list(directory.glob("checkpoint-*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint in {directory}")
    return max(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-")))


def load_model(
    config: ExperimentConfig, checkpoint: Path | None
) -> tuple[Module, ProcessorMixin | PreTrainedTokenizerBase]:
    """Load the base model and LoRA adapter, restoring checkpoint if set."""
    logger.info("Downloading model %s", config.model.name)
    model, processor = FastVisionModel.from_pretrained(
        model_name=config.model.name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=config.model.load_in_4bit,
        offload_layers=config.model.offload_layers,
    )
    # Some model configs ship use_cache=false, which makes generate() recompute every token.
    model.generation_config.use_cache = True

    model = FastModel.get_peft_model(
        model,
        r=config.model.peft.r,
        lora_alpha=config.model.peft.lora_alpha,
        lora_dropout=config.model.peft.lora_dropout,
        target_modules=config.model.peft.target_modules,
        finetune_attention_modules=config.model.peft.finetune_attention_modules,
        finetune_mlp_modules=config.model.peft.finetune_mlp_modules,
        finetune_language_layers=config.model.peft.finetune_language_layers,
        finetune_vision_layers=config.model.peft.finetune_vision_layers,
        finetune_audio_layers=config.model.peft.finetune_audio_layers,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config.rng_seed,
    )
    if checkpoint is not None:
        load_adapter_weights(model, str(checkpoint))

    log_model_params(model)
    return model, processor


def train_cpt(model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig) -> Trainer:
    """Prepare the CPT dataset and build its trainer."""
    logger.info("Starting Continuous Pre-Training (CPT) stage")
    dataset = load_dataset(config.datasets.cpt)
    if config.cpt.packing and config.cpt.prepack_dataset:
        document_count = len(dataset)
        dataset = pack_documents(dataset, tokenizer, config.cpt.seq_len)
        logger.info("Packed cpt: %d documents into %d sequences", document_count, len(dataset))
        trainer_packing = False
    else:
        trainer_packing = config.cpt.packing
    return build_trainer(
        "cpt",
        model,
        tokenizer,
        dataset,
        config,
        packing=trainer_packing,
        packing_strategy="bfd_split",  # best-fit, decreasing doc size order; splits over max_length
    )


def train_sft(model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig) -> Trainer:
    """Prepare the SFT dataset and build its trainer."""
    logger.info("Starting Supervised Fine-Tuning (SFT) stage")
    rows = read_rows(config.datasets.sft)
    dataset = render_conversations_into_text_field(rows, tokenizer, config.model.enable_thinking)
    trainer = build_trainer("sft", model, tokenizer, dataset, config)
    return train_on_responses_only(
        trainer,
        instruction_part=config.model.template.instruction_part,
        response_part=config.model.template.response_part,
    )


def train_rl(model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig) -> Trainer:
    """Prepare the RL dataset and build its trainer."""
    logger.info("Starting Reinforcement Learning (RL) stage")
    # SFTTrainer leaves output_router_logits on for MoE models, which breaks generation in GRPO
    model.config.get_text_config().output_router_logits = False
    rows = read_rows(config.datasets.rl)
    dataset, reward_function, rollout_function = prepare_rl(rows, config.rl.max_turns, config.model.enable_thinking)
    training_args = GRPOConfig(
        output_dir=str(config.output_dir / "checkpoints" / "rl"),
        per_device_train_batch_size=config.rl.batch_size,
        gradient_accumulation_steps=config.rl.gradient_accumulation_steps,
        num_generations=config.rl.num_generations,
        max_completion_length=config.rl.max_completion_length,
        num_train_epochs=config.rl.num_train_epochs,
        learning_rate=config.rl.learning_rate,
        beta=config.rl.beta,
        loss_type="bnpo",
        top_k=None,  # use the model's generation config top_k, else the transformers default
        logging_steps=config.logging_steps,
        max_steps=config.max_steps,
        optim=config.optim,
        report_to="mlflow",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        disable_tqdm=True,  # ProgressCallback breaks in marimo notebooks
        seed=config.rng_seed,
    )
    return GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_function],
        args=training_args,
        train_dataset=dataset,
        rollout_func=rollout_function,
    )


@subprocess_run
def train_stage(stage: StageName, config: ExperimentConfig, checkpoint: Path | None, run_id: str) -> Path:
    """Train stage in a spawned process and return its final checkpoint."""
    with run_context(config, run_id):
        unsloth_init()
        model, processor = load_model(config, checkpoint)
        # Multimodal models return a Processor; text-only training uses its tokenizer.
        tokenizer = getattr(processor, "tokenizer", processor)
        build_stage_trainer = {"cpt": train_cpt, "sft": train_sft, "rl": train_rl}[stage]
        trainer = build_stage_trainer(model, tokenizer, config)
        dataset_path = getattr(config.datasets, stage)
        with mlflow.start_run(run_name=f"{stage}-{config.run_name}", nested=True):
            mlflow.set_tag("stage", stage)
            log_dataset_params(dataset_path, trainer)
            trainer.train()
    return latest_checkpoint(Path(trainer.args.output_dir))


@subprocess_run
def evaluate_stage(stage: StageName, config: ExperimentConfig, checkpoint: Path | None, run_id: str) -> None:
    """Evaluate checkpoint in a spawned process after stage."""
    with run_context(config, run_id):
        unsloth_init()
        model, processor = load_model(config, checkpoint)
        tokenizer = getattr(processor, "tokenizer", processor)
        logger.info("Model evaluation after the %s stage", stage)
        evaluate_model(stage, model, tokenizer, config)


@subprocess_run
def upload_model(config: ExperimentConfig, checkpoint: Path | None, run_id: str, hydra_config: HydraConf) -> None:
    """Upload checkpoint to the Hugging Face Hub in a spawned process."""
    from peft.helpers import rescale_adapter_scale

    with run_context(config, run_id):
        unsloth_init()
        model, processor = load_model(config, checkpoint)
        with rescale_adapter_scale(model, config.model.peft.adapter_scale):
            upload_to_hub(model, processor, config, hydra_config)


@hydra.main(config_path=CONFIG_DIR)
def main(cfg: DictConfig) -> None:
    if not cfg:
        print("Usage: satyrn-unsloth --config-name experiment/<name>")
        return

    config = validate_config(cfg)
    log_path = config.output_dir / "run.log"
    evals_dir = config.output_dir / "evals"
    with tee_output(log_path) as log_file:
        load_secrets()
        log_config(cfg)

        mlflow.enable_system_metrics_logging()
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)

        with mlflow.start_run(run_name=config.run_name) as active_run:
            run_id = active_run.info.run_id
            try:
                log_run_params(config)
                log_code_version()
                checkpoint = Path(config.load_checkpoint) if config.load_checkpoint else None

                if should_evaluate(config, "pre"):
                    logger.info("Model evaluation before training")
                    evaluate_stage("pre", config, checkpoint, run_id)

                for stage in ("cpt", "sft", "rl"):
                    if getattr(config.datasets, stage) is None:
                        continue
                    checkpoint = train_stage(stage, config, checkpoint, run_id)
                    if should_evaluate(config, stage):
                        evaluate_stage(stage, config, checkpoint, run_id)

                if config.push_to_hub:
                    upload_model(config, checkpoint, run_id, HydraConfig.get())

            except KeyboardInterrupt:
                logger.warning("Interrupt signal received")
                raise SystemExit(128 + signal.SIGINT) from None
            except Exception:
                logger.exception("Run failed")
                raise
            finally:
                # Send the Hydra job log to the tracking server
                log_file.flush()
                mlflow.log_text(log_path.read_text(), "train.log")
                if evals_dir.exists():
                    mlflow.log_artifact(shutil.make_archive(str(evals_dir), "zip", evals_dir))

    mlflow.end_run()


if __name__ == "__main__":
    main()
