"""
LoRA fine-tuning of an instruct LLM to answer the GoEmotions 0-shot prompt with the right emotion.
Adapted from the course's part3/utils/fine_tuning.py.

Differences from the course script:
  * the answer is the emotion name instead of a letter (see common.py);
  * examples are given to trl as prompt/completion, so the loss is only computed on the answer
    (the course script trained on the whole chat, instruction and comment included);
  * training time and peak GPU memory are saved in meta_data.json.

Saves <output_dir>/<model>-fold-<k>/lora-adapter, trainer_log_history.json and meta_data.json.
"""
import argparse
import json
import os
import pickle
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import INSTRUCTION, LABELS, MODELS, user_turn


def to_example(text, label):
    return {
        "prompt": [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": user_turn(text)}],
        "completion": [{"role": "assistant", "content": LABELS[label]}],
    }


def train_fold(args, folds, fold):
    fold_dir = f"{args.output_dir}/{args.model_name}-fold-{fold}"
    os.makedirs(fold_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODELS[args.model_name])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"dtype": torch.bfloat16} if args.use_bf16 and torch.cuda.is_available() else {}
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model_name], **kwargs)

    lora_config = LoraConfig(r=args.r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                             target_modules=args.target_modules, bias="none", task_type="CAUSAL_LM")
    training_args = SFTConfig(
        output_dir=fold_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        save_strategy="no",  # we save the adapter ourselves at the end
        max_length=256,
        bf16=args.use_bf16 and torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )

    train = Dataset.from_list([to_example(t, l) for t, l in folds[fold]["training"]])
    valid = Dataset.from_list([to_example(t, l) for t, l in folds[fold]["validation"]])
    trainer = SFTTrainer(model=model, args=training_args, train_dataset=train, eval_dataset=valid,
                         processing_class=tokenizer, peft_config=lora_config)
    trainer.model.print_trainable_parameters()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    train_seconds = time.time() - start
    peak_gpu_mem_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None
    print(f"fold {fold}: training took {train_seconds / 60:.1f} min, peak GPU memory {peak_gpu_mem_gb} GB")

    trainer.model.save_pretrained(f"{fold_dir}/lora-adapter")
    tokenizer.save_pretrained(f"{fold_dir}/lora-adapter")
    with open(f"{fold_dir}/trainer_log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)
    with open(f"{fold_dir}/meta_data.json", "w") as f:
        json.dump({"args": vars(args), "fold": fold, "lora_config": lora_config.to_dict(),
                   "train_config": training_args.to_dict(), "train_seconds": train_seconds,
                   "peak_gpu_mem_gb": peak_gpu_mem_gb,
                   "trainable_parameters": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)},
                  f, indent=2, default=str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", default="projects/project3/data/cross_validation_sets.pkl")
    parser.add_argument("--output_dir", default="projects/project3/lora-models")
    parser.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODELS))
    parser.add_argument("--fold", type=int, default=None, help="default: every fold")
    parser.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_train_epochs", type=float, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=64)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=64)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--eval_strategy", default="epoch", choices=["no", "steps", "epoch"])
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--logging_steps", type=int, default=50)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("CUDA device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    with open(args.input_path, "rb") as f:
        folds = pickle.load(f)[0]
    for fold in (list(folds) if args.fold is None else [args.fold]):
        train_fold(args, folds, fold)


if __name__ == "__main__":
    main()
