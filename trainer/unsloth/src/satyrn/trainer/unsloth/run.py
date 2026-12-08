"""Entry point for the satyrn-unsloth trainer CLI."""

from __future__ import annotations

import json
import logging
import multiprocessing
import shutil
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import hydra
import mlflow
from datasets import Dataset
from git import Repo
from hydra.core.hydra_config import HydraConfig
from mlflow.utils.git_utils import get_git_branch, get_git_commit
from mlflow.utils.mlflow_tags import MLFLOW_GIT_BRANCH, MLFLOW_GIT_COMMIT, MLFLOW_GIT_DIRTY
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
from satyrn.trainer.unsloth.rl.prompt import to_chat_prompt
from satyrn.trainer.unsloth.rl.reward import reward_correct_code
from satyrn.trainer.unsloth.secrets import load_secrets

if TYPE_CHECKING:
    from torch.nn import Module
    from transformers import PreTrainedTokenizerBase, ProcessorMixin, Trainer

logger = logging.getLogger(__name__)
logging.getLogger("satyrn").setLevel(logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)

CONFIG_DIR = str(Path(__file__).resolve().parents[4] / "configs")
LOG_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"


@dataclass(frozen=True)
class StageJob:
    """What a child process needs to run one stage."""

    stage: StageName
    config: ExperimentConfig
    checkpoint: Path | None
    output_dir: Path
    mlflow_run_id: str


def unsloth_init() -> None:
    """Initialize unsloth and patch the training libraries."""
    global FastModel, FastVisionModel, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer, torch, train_on_responses_only
    global rescale_adapter_scale

    # Unsloth must be imported first to patch transformers, accelerate, etc.
    from unsloth import FastModel, FastVisionModel  # noqa: I001
    from unsloth.chat_templates import train_on_responses_only
    from peft.helpers import rescale_adapter_scale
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


def get_output_dir() -> Path:
    """Return the Hydra run directory."""
    return Path(HydraConfig.get().runtime.output_dir)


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
    output_dir: Path,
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
    checkpoint_dir = output_dir / "checkpoints" / name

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


def log_dataset_params(dataset_path: str | list[str], trainer: Trainer) -> None:
    """Record the stage's dataset path and training row count on the active MLflow run."""
    mlflow.log_params({"dataset_path": dataset_path, "dataset_train_rows": len(trainer.train_dataset)})


def log_model_params(config: ExperimentConfig) -> None:
    """Record the model and LoRA settings on the active MLflow run."""
    mlflow.log_params(
        {
            "base_model": config.model.name,
            "lora_rank": config.model.peft.r,
            "lora_alpha": config.model.peft.lora_alpha,
            "lora_dropout": config.model.peft.lora_dropout,
            "lora_targets": ",".join(config.model.peft.target_modules or []),
            "finetune_attention_modules": config.model.peft.finetune_attention_modules,
            "finetune_mlp_modules": config.model.peft.finetune_mlp_modules,
            "finetune_language_layers": config.model.peft.finetune_language_layers,
            "finetune_vision_layers": config.model.peft.finetune_vision_layers,
            "finetune_audio_layers": config.model.peft.finetune_audio_layers,
        }
    )


def log_code_version() -> None:
    """Log the git state of the code and attach the installed packages to the run."""
    code_dir = str(Path(__file__).parent)
    branch, commit = get_git_branch(code_dir), get_git_commit(code_dir)
    dirty = Repo(code_dir, search_parent_directories=True).is_dirty()

    logger.info("Git branch %s, commit %s, uncommitted changes: %s", branch, commit, dirty)
    mlflow.set_tags({MLFLOW_GIT_BRANCH: branch, MLFLOW_GIT_COMMIT: commit, MLFLOW_GIT_DIRTY: str(dirty)})

    packages = sorted(f"{package.metadata['Name']}=={package.version}" for package in distributions())
    mlflow.log_text("\n".join(packages), "pip-freeze.txt")


def evaluate_model(
    stage_name: StageName,
    model: Module,
    tokenizer: PreTrainedTokenizerBase,
    config: ExperimentConfig,
    output_dir: Path,
) -> None:
    """Run every eval against the model as it stands after stage_name."""
    with rescale_adapter_scale(model, config.model.peft.adapter_scale):
        run_eval_qa(stage_name, model, tokenizer)
        logs = run_eval_suite(model, tokenizer, {"stage": stage_name}, output_dir / "evals")
    log_eval_metrics(logs, step=get_args(StageName).index(stage_name))


def load_adapter_weights(model: Module, checkpoint_dir: str) -> None:
    """Load the LoRA adapter weights saved in checkpoint_dir into model."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    adapter_weights_path = Path(checkpoint_dir) / "adapter_model.safetensors"
    logger.info("Loading adapter weights from %s", adapter_weights_path)
    set_peft_model_state_dict(model, load_file(adapter_weights_path))


def final_checkpoint(output_dir: Path, stage: StageName) -> Path:
    """Return the checkpoint of the last training step of stage."""
    stage_dir = output_dir / "checkpoints" / stage
    checkpoints = list(stage_dir.glob("checkpoint-*"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint in {stage_dir}")
    return max(checkpoints, key=lambda path: int(path.name.removeprefix("checkpoint-")))


def load_model(
    config: ExperimentConfig, checkpoint: Path | None
) -> tuple[Module, ProcessorMixin | PreTrainedTokenizerBase, PreTrainedTokenizerBase]:
    """Load the base model with a LoRA adapter holding the weights saved in checkpoint, if any."""
    logger.info("Downloading model %s", config.model.name)
    model, processor = FastVisionModel.from_pretrained(
        model_name=config.model.name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=config.load_in_4bit,
    )
    # Some model configs ship use_cache=false, which makes generate() recompute every token.
    model.generation_config.use_cache = True
    # Multimodal models return a Processor; text-only training uses its tokenizer.
    tokenizer = getattr(processor, "tokenizer", processor)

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
    trainable_params, all_params = model.get_nb_trainable_parameters()
    trainable_percentage = 100 * trainable_params / all_params
    logger.info("Trainable params: %s", f"{trainable_params:,}")
    logger.info("All params: %s", f"{all_params:,}")
    logger.info("Trainable: %.4f%%", trainable_percentage)
    mlflow.log_params(
        {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "params_train": trainable_params,
            "params_total": all_params,
            "params_train_pct": trainable_percentage,
        }
    )
    return model, processor, tokenizer


def train_cpt(model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig, output_dir: Path) -> None:
    """Run the continued pre-training stage."""
    logger.info("Starting Continuous Pre-Training (CPT) stage")
    dataset = load_dataset(config.datasets.cpt)
    packing = config.cpt.packing

    if packing and config.cpt.prepack_dataset:
        packed = pack_documents(dataset, tokenizer, config.cpt.seq_len)
        logger.info("Packed cpt: %d documents into %d sequences", len(dataset), len(packed))
        dataset = packed
        logger.warning("Prepacking done, setting packing=false to avoid double packing")
        packing = False

    trainer = build_trainer(
        "cpt",
        model,
        tokenizer,
        dataset,
        config,
        output_dir,
        packing=packing,
        packing_strategy="bfd_split",  # best-fit, decreasing doc size order; splits over max_length
    )

    with mlflow.start_run(run_name=f"cpt-{config.run_name}", nested=True):
        mlflow.set_tag("stage", "cpt")
        log_dataset_params(config.datasets.cpt, trainer)
        trainer.train()


def train_sft(model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig, output_dir: Path) -> None:
    """Run the supervised fine-tuning stage."""
    logger.info("Starting Supervised Fine-Tuning (SFT) stage")
    rows = read_rows(config.datasets.sft)
    dataset = render_conversations_into_text_field(rows, tokenizer, config.model.enable_thinking)

    trainer = build_trainer("sft", model, tokenizer, dataset, config, output_dir)
    trainer = train_on_responses_only(
        trainer,
        instruction_part=config.model.template.instruction_part,
        response_part=config.model.template.response_part,
    )

    with mlflow.start_run(run_name=f"sft-{config.run_name}", nested=True):
        mlflow.set_tag("stage", "sft")
        log_dataset_params(config.datasets.sft, trainer)
        trainer.train()


def train_rl(model: Module, tokenizer: PreTrainedTokenizerBase, config: ExperimentConfig, output_dir: Path) -> None:
    """Run the reinforcement learning stage."""
    logger.info("Starting Reinforcement Learning (RL) stage")
    # SFTTrainer leaves output_router_logits on for MoE models, which breaks generation in GRPO
    model.config.get_text_config().output_router_logits = False
    dataset = load_dataset(config.datasets.rl)
    dataset = dataset.map(to_chat_prompt)

    training_args = GRPOConfig(
        output_dir=str(output_dir / "checkpoints" / "rl"),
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
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_correct_code],
        args=training_args,
        train_dataset=dataset,
    )

    with mlflow.start_run(run_name=f"rl-{config.run_name}", nested=True):
        mlflow.set_tag("stage", "rl")
        log_dataset_params(config.datasets.rl, trainer)
        trainer.train()


@contextmanager
def stage_process_session(job: StageJob) -> Iterator[None]:
    """Capture the output of a stage process in run.log, set up its libraries and join the MLflow run."""
    with tee_output(job.output_dir / "run.log"):
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout, force=True)
        unsloth_init()
        mlflow.enable_system_metrics_logging()
        mlflow.set_tracking_uri(job.config.mlflow.tracking_uri)
        mlflow.set_experiment(job.config.mlflow.experiment_name)
        with mlflow.start_run(run_id=job.mlflow_run_id, log_system_metrics=False):
            yield


def train_stage(job: StageJob) -> Path:
    """Train job.stage in this process and return the checkpoint of its last step."""
    with stage_process_session(job):
        model, _, tokenizer = load_model(job.config, job.checkpoint)
        train = {"cpt": train_cpt, "sft": train_sft, "rl": train_rl}[job.stage]
        train(model, tokenizer, job.config, job.output_dir)
    return final_checkpoint(job.output_dir, job.stage)


def evaluate_stage(job: StageJob) -> None:
    """Evaluate the model of job.checkpoint as it stands after job.stage in this process."""
    with stage_process_session(job):
        model, _, tokenizer = load_model(job.config, job.checkpoint)
        logger.info("Model evaluation after the %s stage", job.stage)
        evaluate_model(job.stage, model, tokenizer, job.config, job.output_dir)


def upload_stage(job: StageJob) -> None:
    """Publish the model of job.checkpoint to the Hugging Face Hub in this process."""
    with stage_process_session(job):
        model, processor, _ = load_model(job.config, job.checkpoint)
        logger.info("Publishing the model after the %s stage", job.stage)
        with rescale_adapter_scale(model, job.config.model.peft.adapter_scale):
            upload_to_hub(model, processor, job.config)


def run_in_child[Argument, Result](task: Callable[[Argument], Result], argument: Argument) -> Result:
    """Run task(argument) in a new process and return its result; the GPU memory of the process is freed on exit."""
    sys.stdout.flush()
    sys.stderr.flush()
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
        return executor.submit(task, argument).result()


def make_stage_job(stage: StageName, config: ExperimentConfig, checkpoint: Path | None) -> StageJob:
    """Describe stage for a child process of the current Hydra run and MLflow run."""
    return StageJob(stage, config, checkpoint, get_output_dir(), mlflow.active_run().info.run_id)


def train_stage_in_child(stage: StageName, config: ExperimentConfig, checkpoint: Path | None) -> Path:
    """Train stage in a child process starting from checkpoint and return the checkpoint of its last step."""
    return run_in_child(train_stage, make_stage_job(stage, config, checkpoint))


def evaluate_in_child(stage: StageName, config: ExperimentConfig, checkpoint: Path | None) -> None:
    """Run the evals in a child process on the model saved at checkpoint, the end of stage."""
    run_in_child(evaluate_stage, make_stage_job(stage, config, checkpoint))


def upload_in_child(stage: StageName, config: ExperimentConfig, checkpoint: Path | None) -> None:
    """Publish the model saved at checkpoint, the end of stage, to the Hugging Face Hub in a child process."""
    run_in_child(upload_stage, make_stage_job(stage, config, checkpoint))


def run_stages(config: ExperimentConfig) -> None:
    """Run the configured stages, each in its own child process, handing the checkpoint on to the next."""
    checkpoint = Path(config.load_checkpoint) if config.load_checkpoint else None
    last_stage: StageName = "pre"

    if should_evaluate(config, "pre"):
        logger.info("Model evaluation before training")
        evaluate_in_child("pre", config, checkpoint)

    for stage in ("cpt", "sft", "rl"):
        if getattr(config.datasets, stage) is None:
            continue
        checkpoint = train_stage_in_child(stage, config, checkpoint)
        last_stage = stage
        if should_evaluate(config, stage):
            evaluate_in_child(stage, config, checkpoint)

    if config.push_to_hub:
        upload_in_child(last_stage, config, checkpoint)


@hydra.main(config_path=CONFIG_DIR)
def main(cfg: DictConfig) -> None:
    if not cfg:
        print("Usage: satyrn-unsloth --config-name experiment/<name>")
        return

    output_dir = get_output_dir()
    log_path = output_dir / "run.log"
    evals_dir = output_dir / "evals"
    with tee_output(log_path) as log_file:
        load_secrets()
        log_config(cfg)
        config = validate_config(cfg)

        mlflow.enable_system_metrics_logging()
        mlflow.set_tracking_uri(config.mlflow.tracking_uri)
        mlflow.set_experiment(config.mlflow.experiment_name)

        with mlflow.start_run(run_name=config.run_name):
            try:
                log_model_params(config)
                log_code_version()
                run_stages(config)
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
