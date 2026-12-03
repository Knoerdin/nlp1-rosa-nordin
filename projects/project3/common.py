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
    "llama-1b-instruct": "meta-llama/Llama-3.2-1B-Instruct",   # other family, closest in size to Qwen 0.5B
    "llama-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
}

INSTRUCTION = (
    "You are a bot that predicts the emotion expressed in a Reddit comment.\n"
    f"The options are: {', '.join(LABELS)}.\n"
    "Just respond with the name of the emotion."
)

# Short definitions of the 28 GoEmotions emotions, paraphrasing the definitions given to the annotators
# (Demszky et al., 2020, GoEmotions, Table 2). Only used by the "definitions" instruction.
DEFINITIONS = {
    "admiration": "finding something impressive or worthy of respect",
    "amusement": "finding something funny or being entertained",
    "anger": "a strong feeling of displeasure or antagonism",
    "annoyance": "mild anger, irritation",
    "approval": "having or expressing a favorable opinion",
    "caring": "displaying kindness and concern for others",
    "confusion": "lack of understanding, uncertainty",
    "curiosity": "a strong desire to know or learn something",
    "desire": "a strong feeling of wanting something or wishing for something to happen",
    "disappointment": "sadness or displeasure caused by the nonfulfillment of one's hopes or expectations",
    "disapproval": "having or expressing an unfavorable opinion",
    "disgust": "revulsion or strong disapproval aroused by something unpleasant or offensive",
    "embarrassment": "self-consciousness, shame, or awkwardness",
    "excitement": "feeling of great enthusiasm and eagerness",
    "fear": "being afraid or worried",
    "gratitude": "a feeling of thankfulness and appreciation",
    "grief": "intense sorrow, especially caused by someone's death",
    "joy": "a feeling of pleasure and happiness",
    "love": "a strong positive emotion of regard and affection",
    "nervousness": "apprehension, worry, anxiety",
    "optimism": "hopefulness and confidence about the future or the success of something",
    "pride": "pleasure or satisfaction due to one's own achievements or the achievements of those close to oneself",
    "realization": "becoming aware of something",
    "relief": "reassurance and relaxation following release from anxiety or distress",
    "remorse": "regret or guilty feeling",
    "sadness": "emotional pain, sorrow",
    "surprise": "feeling astonished, startled by something unexpected",
    "neutral": "no particular emotion is expressed",
}

# Instruction variants for question 1 ("does the instruction affect performance?"). generate.py --instruction
INSTRUCTIONS = {
    # the tutorial-style prompt (also used for fine-tuning)
    "default": INSTRUCTION,
    # bare task description: no role, no answer-format hint
    "minimal": f"Which emotion does this Reddit comment express? Choose one of: {', '.join(LABELS)}.",
    # the default prompt plus a one-line definition of every emotion
    "definitions": (
        "You are a bot that predicts the emotion expressed in a Reddit comment.\n"
        "The options are:\n"
        + "".join(f"- {name}: {DEFINITIONS.get(name, '')}\n" for name in LABELS)
        + "Just respond with the name of the emotion."
    ),
}


def user_turn(text: str) -> str:
    return f"Input: {text}\nAnswer:"


def few_shot_instruction(training, num_examples_per_class: int, rng, order: str = "by_class",
                         instruction: str = INSTRUCTION) -> str:
    """`instruction` followed by num_examples_per_class random training examples of every class.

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
    return f"{instruction}\nHere are some examples of inputs and outputs:\n{shots}"


# ---------------------------------------------------------------- third stress test: typos

_KEYBOARD_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_NEIGHBOURS = {}
for _r, _row in enumerate(_KEYBOARD_ROWS):
    for _c, _ch in enumerate(_row):
        _NEIGHBOURS[_ch] = "".join(
            _KEYBOARD_ROWS[r][c] for r in (_r - 1, _r, _r + 1) for c in (_c - 1, _c, _c + 1)
            if 0 <= r < 3 and 0 <= c < len(_KEYBOARD_ROWS[r]) and (r, c) != (_r, _c))


def _typo(word: str, rng) -> str:
    """One random typing error inside a word: swap two neighbouring letters, drop a letter,
    double a letter, or hit a neighbouring key instead of the right one."""
    i = rng.randrange(1, len(word) - 1) if len(word) > 2 else 0   # keep the first letter, like most typos
    kind = rng.choice(["swap", "delete", "double", "neighbour"])
    if kind == "swap" and i + 1 < len(word):
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "delete":
        return word[:i] + word[i + 1:]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    near = _NEIGHBOURS.get(word[i].lower())
    if near:
        new = rng.choice(near)
        return word[:i] + (new.upper() if word[i].isupper() else new) + word[i + 1:]
    return word[:i] + word[i + 1:]


def add_typos(text: str, rate: float, rng) -> str:
    """Every word of at least 3 letters gets one typo with probability `rate`.
    The [NAME]/[RELIGION] placeholders of GoEmotions are left alone."""
    def maybe(m):
        word = m.group(0)
        if word.isupper() and m.start() > 0 and text[m.start() - 1] == "[":
            return word
        return _typo(word, rng) if rng.random() < rate else word
    return re.sub(r"[A-Za-z]{3,}", maybe, text)


_LABEL_PATTERNS = [(i, re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)) for i, name in enumerate(LABELS)]


def parse_generated_string(generated_string: str) -> int:
    """Index of the label whose name appears first in the answer, or -1 if no label name appears."""
    hits = [(m.start(), i) for i, pattern in _LABEL_PATTERNS if (m := pattern.search(generated_string))]
    return min(hits)[1] if hits else -1


def prediction_file(output_path, model_name: str, instruction_type: str, fold) -> str:
    return os.path.join(output_path, f"{model_name}_{instruction_type}_{fold}.json")


def is_prediction_file(name: str) -> bool:
    """<model>_<instruction type>_<fold>.json, not the .meta.json resource files next to them."""
    return name.endswith(".json") and not name.endswith(".meta.json")


def write_meta(prediction_path: str, **meta):
    """Resources used for one prediction file (time, GPU memory, ...), saved as <file>.meta.json."""
    with open(prediction_path.replace(".json", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def all_runs(output_path) -> list:
    """(model, instruction type) of every prediction file in output_path."""
    if not os.path.isdir(output_path):
        return []
    names = [n[:-len(".json")].rsplit("_", 2) for n in os.listdir(output_path) if is_prediction_file(n)]
    return sorted({(model, itype) for model, itype, _ in names})


def load_predictions(output_path, model_name: str, instruction_type: str) -> dict:
    """{fold: predictions} for every prediction file of this model and instruction type."""
    out = {}
    if not os.path.isdir(output_path):
        return out
    for name in sorted(os.listdir(output_path)):
        if not is_prediction_file(name):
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
