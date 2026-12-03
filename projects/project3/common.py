"""
Shared code for the Project 3 scripts and notebook: the GoEmotions labels, the prompt,
how we turn the model's answer into a label, and how we score prediction files.

Adapted from the course's part3/utils (written for AG News with 4 classes, answers A-D).
With 28 emotions we cannot use letters, so the model answers with the emotion's name.
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT3_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT3_DIR.parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "projects"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src import data  # noqa: E402  (our GoEmotions loader from Projects 1 & 2)

DATA_DIR = PROJECT3_DIR / "data"
PREDICTIONS_DIR = PROJECT3_DIR / "predictions"
LORA_DIR = PROJECT3_DIR / "lora-models"

# Same label set as Projects 1 & 2. "ekman" (7) or "sentiment" (4) also work, but then
# re-run the data cells of the notebook so the pickles use the same labels.
LABEL_MODE = "fine"
LABELS = {"fine": data.EMOTIONS, "ekman": list(data.EKMAN), "sentiment": list(data.SENTIMENT)}[LABEL_MODE]

MODELS = {
    "qwen-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

INSTRUCTION = (
    "You are a bot that predicts the emotion expressed in a Reddit comment.\n"
    f"The options are: {', '.join(LABELS)}.\n"
    "Just respond with the name of the emotion."
)


def user_turn(text: str) -> str:
    return f"Input: {text}\nAnswer:"


def few_shot_instruction(training, num_examples_per_class: int, rng, order: str = "by_class") -> str:
    """INSTRUCTION followed by num_examples_per_class random training examples of every class.

    order: "by_class" (all examples of class 0, then class 1, ...) or "shuffled".
    """
    by_label = defaultdict(list)
    for text, label in training:
        by_label[label].append(text)
    examples = [(text, label) for label in sorted(by_label)
                for text in rng.sample(by_label[label], num_examples_per_class)]
    if order == "shuffled":
        rng.shuffle(examples)
    elif order != "by_class":
        raise ValueError(f"unknown example order {order!r}")
    shots = "".join(f"Input: {text}\nAnswer: {LABELS[label]}\n" for text, label in examples)
    return f"{INSTRUCTION}\nHere are some examples of inputs and outputs:\n{shots}"


_LABEL_PATTERNS = [(i, re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)) for i, name in enumerate(LABELS)]


def parse_generated_string(generated_string: str) -> int:
    """Index of the label whose name appears first in the answer, or -1 if no label name appears."""
    hits = [(m.start(), i) for i, pattern in _LABEL_PATTERNS if (m := pattern.search(generated_string))]
    return min(hits)[1] if hits else -1


def prediction_file(output_path, model_name: str, instruction_type: str, fold) -> str:
    return os.path.join(output_path, f"{model_name}_{instruction_type}_{fold}.json")


def load_predictions(output_path, model_name: str, instruction_type: str) -> dict:
    """{fold: predictions} for every prediction file of this model and instruction type."""
    out = {}
    if not os.path.isdir(output_path):
        return out
    for name in sorted(os.listdir(output_path)):
        if not name.endswith(".json"):
            continue
        model, itype, fold = name[: -len(".json")].rsplit("_", 2)
        if model == model_name and itype == instruction_type:
            with open(os.path.join(output_path, name)) as f:
                out[fold] = json.load(f)
    return out


def evaluate_predictions(output_path, model_name: str, instruction_type: str) -> dict:
    """{fold: metrics}. Macro averages are over the classes that occur in the gold labels,
    so an unparseable answer (-1) counts as wrong but is not treated as an extra class."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    results = {}
    for fold, preds in load_predictions(output_path, model_name, instruction_type).items():
        gold = [v["label"] for v in preds.values()]
        pred = [v["predicted_label"] for v in preds.values()]
        labels = sorted(set(gold))
        kw = dict(labels=labels, average="macro", zero_division=0)
        results[fold] = {
            "accuracy": accuracy_score(gold, pred),
            "macro_precision": precision_score(gold, pred, **kw),
            "macro_recall": recall_score(gold, pred, **kw),
            "macro_f1": f1_score(gold, pred, **kw),
            "invalid_rate": sum(p == -1 for p in pred) / len(pred),
            "n": len(pred),
        }
    return results
