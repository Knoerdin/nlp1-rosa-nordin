"""
The earlier models next to the LLMs: train the best Project 1 and Project 2 systems again, with the same recipe and
on the same folds, and let them predict everything the LLMs predict.

  p1-mlp-indicator   Project 1: BPE token indicators -> one-hidden-layer MLP (part1.smlp.SparseMLP), 10 epochs
  p2-pool-glove200   Project 2: frozen GloVe Twitter 200d, mean pooling -> MLP, early stopping
  p2-lstm-glove200   Project 2: frozen GloVe Twitter 200d, LSTM (part2.clslib.LSTMEncoder) -> MLP, early stopping

For every fold: train on the training part (best epoch by validation loss, as in Projects 1 & 2) and predict the
validation part. The fold-0 model also predicts the stress tests: the OOD tweets, the paraphrases and the typos
(whichever exist when the script runs).

Predictions are written exactly like generate.py does, with "supervised" as the instruction type, so the notebook
treats these models like any other run:
  predictions/<model>_supervised_<fold>.json             in-distribution
  predictions/{ood,paraphrases,typos}/<model>_supervised_0.json
plus a .meta.json next to each with training/inference time.

Needs (made by the Data section of project3.ipynb, so nothing has to be rebuilt on Snellius):
  data/cross_validation_sets.pkl, data/p1_tokenizer.json, data/glove200_small.npz
"""
import argparse
import json
import os
import pickle
import time

import nltk
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

import common  # noqa: F401  (puts the repository's part1/part2/src on the path)
from common import DATA_DIR, LABELS, PREDICTIONS_DIR, prediction_file, write_meta
from part1 import smlp
from part2 import clslib as p2_clslib
from part2 import experiment as p2_experiment

SYSTEMS = {
    # Project 1's best (02_experiments.ipynb: mlp__indicator, smlp_args + part1.smlp defaults)
    "p1-mlp-indicator": dict(kind="p1", hidden_dim=128, dropout=0.1, num_epochs=10, patience=None,
                             batch_size=64, learning_rate=1e-3, weight_decay=1e-4),
    # Project 2's baselines (embedding.ipynb BASE): pool__glove200 and lstm__glove200
    "p2-pool-glove200": dict(kind="pool", hidden_dim=128, dropout=0.1, num_epochs=20, patience=3,
                             batch_size=64, learning_rate=1e-3, weight_decay=1e-4),
    "p2-lstm-glove200": dict(kind="lstm", lstm_hidden=128, hidden_dim=128, dropout=0.1, num_epochs=20, patience=3,
                             batch_size=64, learning_rate=1e-3, weight_decay=1e-4),
}
STRESS_SETS = {   # name -> (pickle, how to read it); predicted by the fold-0 model
    "ood": (DATA_DIR / "ood_set.pkl", lambda d: d[0][0]["validation"]),
    "paraphrases": (DATA_DIR / "paraphrases" / "DipperParaphraser" / "0" / "paraphrases_for_generation.pkl", lambda d: d),
    "typos": (DATA_DIR / "typos_set.pkl", lambda d: d),
}
PAD, UNK = 0, 1


class MLP(nn.Module):
    """The MLP head of Project 2 (embedding.ipynb), i.e. part1.smlp.SparseMLP with a dense first layer."""

    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.2):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Sequential(nn.Linear(hidden_dim, num_classes), nn.LogSoftmax(dim=-1))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return self.output(self.dropout(self.activation(x @ self.weight + self.bias)))


# ---------------------------------------------------------------- inputs per kind of model

class P1Inputs:
    """Token indicators over Project 1's BPE vocabulary, as sparse rows (part1.smlp's input)."""

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(DATA_DIR / "p1_tokenizer.json"))
        self.dim = self.tokenizer.get_vocab_size()

    def loader(self, pairs, batch_size, shuffle):
        rows, cols = [], []
        for r, (text, _) in enumerate(pairs):
            ids = sorted(set(self.tokenizer.encode(text).ids))
            rows += [r] * len(ids)
            cols += ids
        x = csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(pairs), self.dim))
        dataset = smlp.SparseDataset(x, [int(y) for _, y in pairs])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=smlp.sparse_collate)

    def model(self, cfg):
        return smlp.SparseMLP(self.dim, cfg["hidden_dim"], len(LABELS), dropout=cfg["dropout"])


class P2Inputs:
    """GloVe ids from Project 2's tokenizer (lowercase, keep punctuation, keep stopwords) and the small GloVe table."""

    def __init__(self):
        saved = np.load(DATA_DIR / "glove200_small.npz")
        self.vocab = p2_clslib.Vocabulary(["<pad>", "<unk>", *saved["words"].tolist()], default="<unk>", frozen=True)
        self.matrix = torch.as_tensor(saved["matrix"])
        self.tokenizer = p2_clslib.BasicTokenizer(lowercase=True, remove_punct=False, remove_stopwords=False,
                                                  vocab=self.vocab)

    def loader(self, pairs, batch_size, shuffle):
        ids = [self.tokenizer.ids(text) or [UNK] for text, _ in pairs]   # an empty text would break the LSTM
        dataset = p2_experiment.LabelledCorpus(ids, [int(y) for _, y in pairs])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                          collate_fn=lambda b: p2_experiment.collate_labelled_texts(b, padding_value=PAD))

    def model(self, cfg):
        if cfg["kind"] == "pool":
            enc = p2_clslib.EmbedAndPoolEncoder(self.matrix, padding_idx=PAD, freeze_embeddings=True)
        else:
            enc = p2_clslib.LSTMEncoder(cfg["lstm_hidden"], self.matrix, padding_idx=PAD, freeze_embeddings=True)
        return nn.Sequential(enc, MLP(enc.enc_dim, cfg["hidden_dim"], len(LABELS), dropout=cfg["dropout"]))


# ---------------------------------------------------------------- training and prediction

def run_epoch(model, loader, device, optimizer=None, criterion=nn.NLLLoss()):
    """One pass over loader; trains if an optimizer is given. Returns (mean loss, predictions)."""
    model.train(optimizer is not None)
    total, n, preds = 0.0, 0, []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logprobs = model(x)
            loss = criterion(logprobs, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            preds.append(logprobs.argmax(-1).cpu())
    return total / n, torch.cat(preds).numpy()


def train(inputs, cfg, training, validation, device, seed):
    """Best epoch by validation loss (+ early stopping if cfg['patience']). Returns (model, info)."""
    torch.manual_seed(seed)
    model = inputs.model(cfg).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    train_loader = inputs.loader(training, cfg["batch_size"], shuffle=True)
    val_loader = inputs.loader(validation, 512, shuffle=False)
    best = (None, float("inf"), None)   # epoch, val loss, state
    start = time.time()
    for epoch in range(cfg["num_epochs"]):
        run_epoch(model, train_loader, device, optimizer)
        val_loss, _ = run_epoch(model, val_loader, device)
        print(f"  epoch {epoch + 1:02d}  val loss {val_loss:.4f}", flush=True)
        if val_loss <= best[1]:
            best = (epoch, val_loss, {k: v.detach().clone() for k, v in model.state_dict().items()})
        elif cfg["patience"] and epoch - best[0] >= cfg["patience"]:
            break
    model.load_state_dict(best[2])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"train_seconds": time.time() - start, "best_epoch": best[0], "epochs_run": epoch + 1,
                   "trainable_parameters": n_params}


def predict_and_save(model, inputs, data, device, path, **meta):
    start = time.time()
    _, preds = run_epoch(model, inputs.loader(data, 512, shuffle=False), device)
    seconds = time.time() - start
    results = {str(i): {"sentence": text, "generated_string": LABELS[int(p)], "predicted_label": int(p),
                        "label": int(label)} for i, ((text, label), p) in enumerate(zip(data, preds))}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    write_meta(path, inference_seconds=seconds, n=len(data), seconds_per_item=seconds / max(len(data), 1),
               device=str(device), **meta)
    acc = float(np.mean([r["predicted_label"] == r["label"] for r in results.values()]))
    print(f"  saved {path}  (accuracy {acc:.4f}, {seconds:.1f}s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--input_path", default=str(DATA_DIR / "cross_validation_sets.pkl"))
    parser.add_argument("--output_path", default=str(PREDICTIONS_DIR))
    parser.add_argument("--fold", type=int, default=None, help="default: every fold")
    parser.add_argument("--stress_fold", type=int, default=0, help="the fold whose model predicts the stress tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", download_dir=os.environ.get("NLTK_DATA"))

    with open(args.input_path, "rb") as f:
        folds = pickle.load(f)[0]
    stress = {}
    for name, (path, read) in STRESS_SETS.items():
        if path.is_file():
            with open(path, "rb") as f:
                stress[name] = read(pickle.load(f))
        else:
            print(f"no {name} set at {path}: skipped (run this script again once it exists)")

    device = torch.device(args.device)
    print("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else device)
    inputs = {}
    for system in args.systems:
        cfg = SYSTEMS[system]
        kind = "p1" if cfg["kind"] == "p1" else "p2"
        if kind not in inputs:
            inputs[kind] = P1Inputs() if kind == "p1" else P2Inputs()
        for fold in (list(folds) if args.fold is None else [args.fold]):
            print(f"=== {system}, fold {fold}", flush=True)
            model, info = train(inputs[kind], cfg, folds[fold]["training"], folds[fold]["validation"], device,
                                args.seed)
            meta = dict(system=system, config=cfg, fold=fold, **info)
            predict_and_save(model, inputs[kind], folds[fold]["validation"], device,
                             prediction_file(args.output_path, system, "supervised", fold), **meta)
            if fold == args.stress_fold:
                for name, data in stress.items():
                    predict_and_save(model, inputs[kind], data, device,
                                     prediction_file(os.path.join(args.output_path, name), system, "supervised", fold),
                                     **meta)


if __name__ == "__main__":
    main()
