"""
Classify GoEmotions comments by prompting an LLM (0-shot or few-shot), optionally with a LoRA adapter.
Adapted from the course's part3/utils/generate.py.

Input is a pickle with either
  * cross-validation folds: [ {fold: {"training": [(text, label)], "validation": [(text, label)]}} ]
    -> predicts the validation set of --fold (or of every fold), or
  * a flat list [(text, label)] (the paraphrases from paraphrase.py)
    -> predicts all of it; --fold says which fold's training set / adapter to use.

Writes <output_path>/<model_name>_<instruction_type>_<fold>.json, plus a .instruction.txt with the prompt used.
"""
import argparse
import json
import os
import pickle
import random
import time

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from common import (INSTRUCTIONS, MODELS, few_shot_instruction, parse_generated_string, prediction_file, user_turn,
                    write_meta)


class Generation:
    def __init__(self, model_name: str, device: str, max_new_tokens: int = 20, use_bf16: bool = True,
                 adapter_path: str = None):
        self.device = device
        self.max_new_tokens = max_new_tokens
        kwargs = {"dtype": torch.bfloat16} if use_bf16 and device == "cuda" else {}

        base = AutoModelForCausalLM.from_pretrained(MODELS[model_name], **kwargs)
        if adapter_path is not None:
            self.model = PeftModel.from_pretrained(base, adapter_path)
            self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        else:
            self.model = base
            self.tokenizer = AutoTokenizer.from_pretrained(MODELS[model_name])

        # Left-padding is required for correct batched generation with decoder-only LMs
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model.to(device)
        self.model.eval()

    def _prompt_ids(self, text: str, instruction: str) -> list:
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": user_turn(text)}]
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"):  # newer transformers return a BatchEncoding
            ids = ids["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if len(ids) > 0 and isinstance(ids[0], list):
            ids = ids[0]
        return ids

    def generate(self, texts: list, instruction: str, do_sample: bool, seed: int = 0,
                 temperature: float = 1.0, top_p: float = 1.0) -> list:
        padded = self.tokenizer.pad({"input_ids": [self._prompt_ids(t, instruction) for t in texts]},
                                    padding=True, return_tensors="pt")
        input_ids = padded["input_ids"].to(self.device)
        sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p} if do_sample else {"do_sample": False}
        if do_sample:
            set_seed(seed)
        with torch.inference_mode():
            outputs = self.model.generate(input_ids, attention_mask=padded["attention_mask"].to(self.device),
                                          max_new_tokens=self.max_new_tokens, pad_token_id=self.tokenizer.pad_token_id,
                                          **sampling)
        return self.tokenizer.batch_decode(outputs[:, input_ids.shape[-1]:], skip_special_tokens=True)


def predict(gen, data, instruction, args):
    """Predictions for [(text, label)]. Like the course code: one decoding pass, then up to 3 sampling
    retries for answers that contain no label name."""
    data = list(data)
    results = {}
    greedy = args.decoding == "greedy"
    for start in tqdm(range(0, len(data), args.batch_size), desc="generate"):
        batch = data[start:start + args.batch_size]
        answers = gen.generate([t for t, _ in batch], instruction, do_sample=not greedy, seed=args.seed + start,
                               temperature=args.temperature, top_p=args.top_p)
        for i, ((text, label), answer) in enumerate(zip(batch, answers)):
            results[start + i] = {"sentence": text, "generated_string": answer,
                                  "predicted_label": parse_generated_string(answer), "label": label}

    for retry in range(args.retries):
        failed = [i for i, r in results.items() if r["predicted_label"] == -1]
        print(f"retry {retry + 1}: {len(failed)} answers without a label")
        if not failed:
            break
        for start in range(0, len(failed), args.batch_size):
            idxs = failed[start:start + args.batch_size]
            answers = gen.generate([results[i]["sentence"] for i in idxs], instruction, do_sample=True,
                                   seed=args.seed + retry + 1)
            for i, answer in zip(idxs, answers):
                results[i]["generated_string"] = answer
                results[i]["predicted_label"] = parse_generated_string(answer)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", default="projects/project3/data/cross_validation_sets.pkl")
    parser.add_argument("--output_path", default="projects/project3/predictions")
    parser.add_argument("--examples_path", default=None,
                        help="folds to take few-shot examples from; default: the --input_path folds, or "
                             "projects/project3/data/cross_validation_sets.pkl if --input_path is a flat list")
    parser.add_argument("--model_name", default="qwen-0.5b-instruct", choices=list(MODELS))
    parser.add_argument("--adapter_path", default=None,
                        help="directory with <model>-fold-<k>/lora-adapter; the model is saved as <model>-ft-lora")
    parser.add_argument("--instruction_type", default="0-shot", choices=["0-shot", "few-shot"])
    parser.add_argument("--instruction", default="default", choices=list(INSTRUCTIONS),
                        help="which instruction text (common.INSTRUCTIONS); non-default ones are added to the file name")
    parser.add_argument("--num_examples_per_class", type=int, default=1)
    parser.add_argument("--example_order", default="by_class", choices=["by_class", "shuffled"])
    parser.add_argument("--fold", type=int, default=None, help="default: every fold (fold 0 for a flat list)")
    parser.add_argument("--decoding", default="greedy", choices=["greedy", "sample"])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default=None, help="added to the instruction type in the file name, e.g. few-shot-k3")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.input_path, "rb") as f:
        sets = pickle.load(f)
    is_folds = isinstance(sets[0], dict)
    folds = sets[0] if is_folds else None
    example_folds = folds
    if args.instruction_type == "few-shot" and (args.examples_path or not is_folds):
        with open(args.examples_path or "projects/project3/data/cross_validation_sets.pkl", "rb") as f:
            example_folds = pickle.load(f)[0]
    if is_folds:
        fold_ids = list(folds) if args.fold is None else [args.fold]
    else:
        fold_ids = [args.fold if args.fold is not None else 0]

    model_name = args.model_name + ("-ft-lora" if args.adapter_path else "")
    instruction_type = (args.instruction_type + (f"-{args.instruction}" if args.instruction != "default" else "")
                        + (f"-{args.tag}" if args.tag else ""))
    os.makedirs(args.output_path, exist_ok=True)

    gen = None
    for fold in fold_ids:
        if args.instruction_type == "few-shot":
            rng = random.Random(args.seed)
            instruction = few_shot_instruction(example_folds[fold]["training"], args.num_examples_per_class, rng,
                                               args.example_order, instruction=INSTRUCTIONS[args.instruction])
        else:
            instruction = INSTRUCTIONS[args.instruction]
        print(f"=== fold {fold}\n{instruction}\n===")

        adapter = f"{args.adapter_path}/{args.model_name}-fold-{fold}/lora-adapter" if args.adapter_path else None
        if gen is None or adapter is not None:  # one adapter per fold; the base model is loaded once
            gen = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gen = Generation(args.model_name, args.device, max_new_tokens=args.max_new_tokens, adapter_path=adapter)

        data = folds[fold]["validation"] if is_folds else sets
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        results = predict(gen, data, instruction, args)
        seconds = time.time() - start

        out = prediction_file(args.output_path, model_name, instruction_type, fold)
        with open(out, "w") as f:
            json.dump({str(k): v for k, v in results.items()}, f, indent=2)
        with open(out.replace(".json", ".instruction.txt"), "w") as f:
            f.write(instruction)
        write_meta(out, inference_seconds=seconds, n=len(results), seconds_per_item=seconds / max(len(results), 1),
                   peak_gpu_mem_gb=torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None,
                   device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device,
                   args=vars(args))
        print("saved", out)


if __name__ == "__main__":
    main()
