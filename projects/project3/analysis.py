"""
Helpers for analysis.ipynb (results, comparisons, resources, stress tests). Reads prediction files only.

Every run (LLM or supervised baseline) is identified by (model, prompt) = the first two parts of its
prediction file name, and is shown as "model | prompt".
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

import common  # noqa: F401  (repository on the path)
from common import (DATA_DIR, PREDICTIONS_DIR, PROJECT3_DIR, REPO_ROOT, all_runs, evaluate_predictions,
                    load_predictions)
from part1.analysis import BenavoliCorrelatedT

METRICS = ["accuracy", "macro_f1", "macro_precision", "macro_recall", "invalid_rate"]


def run_label(model, prompt):
    return f"{model} | {prompt}"


# ---------------------------------------------------------------- in-distribution

def results_table(output_path=PREDICTIONS_DIR):
    """One row per (run, fold) with all metrics."""
    rows = []
    for model, prompt in all_runs(output_path):
        for fold, metrics in evaluate_predictions(output_path, model, prompt).items():
            rows.append({"model": model, "prompt": prompt, "run": run_label(model, prompt), "fold": fold, **metrics})
    return pd.DataFrame(rows)


def summary(results):
    """Mean and std over folds per run, best macro-F1 first."""
    table = results.groupby(["model", "prompt"])[METRICS + ["fold"]].agg(
        {**{m: ["mean", "std"] for m in METRICS}, "fold": "count"})
    table.columns = [f"{m} {s}" if m != "fold" else "folds" for m, s in table.columns]
    return table.sort_values("macro_f1 mean", ascending=False).round(3)


def fold_scores(results, metric="accuracy", complete_only=True):
    """{run: [metric per fold 0..k-1]}; runs without every fold are left out (the Bayesian test needs pairs)."""
    k = results["fold"].nunique()
    out = {}
    for run, g in results.groupby("run"):
        if complete_only and len(g) < k:
            continue
        out[run] = g.sort_values("fold", key=lambda s: s.astype(int))[metric].tolist()
    return out


def bayesian_comparisons(scores, comparisons, rope=0.01, plot=False):
    """Benavoli correlated t-test (course code) on per-fold scores. mean diff = B - A."""
    rows = []
    for a, b in comparisons:
        if a not in scores or b not in scores:
            print(f"skipped {a} vs {b}: not available for every fold")
            continue
        test = BenavoliCorrelatedT(scores[a], scores[b], names=[a, b])
        p_a, p_tie, p_b = test.probs(rope)
        rows.append({"A": a, "B": b, "mean diff (B-A)": test.mean_diff, "std": test.std,
                     "P(A better)": p_a, "P(equivalent)": p_tie, "P(B better)": p_b})
        if plot:
            test.plot(rope)
            plt.show()
    return pd.DataFrame(rows).round(3)


def plot_overview(results, metrics=("accuracy", "macro_f1")):
    """Horizontal bars: mean over folds with the fold std as error bar, one panel per metric."""
    agg = results.groupby("run")[list(metrics)].agg(["mean", "std"])
    agg = agg.sort_values((metrics[-1], "mean"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 0.35 * len(agg) + 1.5), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        colors = ["#888888" if "supervised" in r else "#2a78d6" for r in agg.index]
        ax.barh(agg.index, agg[(m, "mean")], xerr=agg[(m, "std")].fillna(0), color=colors, capsize=2)
        ax.set(title=m.replace("_", " "), xlim=(0, None))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("In-distribution (5 folds): LLM runs in blue, Project 1/2 models in grey", y=1.0)
    fig.tight_layout()
    return fig


def compare_with_saved_results():
    """The retrained baselines next to the numbers saved in Projects 1 & 2 (they should be about the same)."""
    saved = {"p1-mlp-indicator": REPO_ROOT / "projects/project1/results/mlp__indicator.json",
             "p2-pool-glove200": REPO_ROOT / "projects/project2/results/pool__glove200.json",
             "p2-lstm-glove200": REPO_ROOT / "projects/project2/results/lstm__glove200.json"}
    rows = {}
    for model, path in saved.items():
        if path.is_file():
            acc = list(json.loads(path.read_text())["accuracies"].values())
            rows[model] = {"saved CV accuracy": np.mean(acc), "saved std": np.std(acc)}
    return pd.DataFrame(rows).T


def pooled(model, prompt, output_path=PREDICTIONS_DIR):
    """(gold, predicted) labels of all folds of one run, concatenated."""
    gold, pred = [], []
    for preds in load_predictions(output_path, model, prompt).values():
        gold += [v["label"] for v in preds.values()]
        pred += [v["predicted_label"] for v in preds.values()]
    return np.array(gold), np.array(pred)


def majority_baseline(results_like_run=("p2-lstm-glove200", "supervised")):
    """Always predicting the most frequent emotion of each fold's validation set (neutral): accuracy and macro-F1."""
    from sklearn.metrics import f1_score
    rows = []
    for fold, preds in load_predictions(PREDICTIONS_DIR, *results_like_run).items():
        gold = np.array([v["label"] for v in preds.values()])
        majority = np.bincount(gold).argmax()
        rows.append({"fold": fold, "accuracy": (gold == majority).mean(),
                     "macro_f1": f1_score(gold, np.full_like(gold, majority), labels=sorted(set(gold)),
                                          average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def per_class_f1(runs, labels, output_path=PREDICTIONS_DIR):
    """Emotion x run table of F1 (all folds pooled), with the share of each emotion in the data."""
    from sklearn.metrics import f1_score
    table = {}
    for model, prompt in runs:
        gold, pred = pooled(model, prompt, output_path)
        if len(gold):
            table[run_label(model, prompt)] = f1_score(gold, pred, labels=range(len(labels)), average=None,
                                                       zero_division=0)
    table = pd.DataFrame(table, index=labels)
    gold, _ = pooled(*runs[-1], output_path)
    table.insert(0, "share of data", np.bincount(gold, minlength=len(labels)) / len(gold))
    return table.sort_values("share of data", ascending=False).round(3)


def plot_per_class_f1(table):
    fig, ax = plt.subplots(figsize=(1.6 * table.shape[1] + 3, 0.32 * len(table) + 1.5))
    data = table.drop(columns="share of data")
    im = ax.imshow(data.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(data.shape[1]), [c.replace(" | ", "\n") for c in data.columns], fontsize=8)
    ax.set_yticks(range(len(data)), [f"{e} ({s:.1%})" for e, s in zip(data.index, table["share of data"])],
                  fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="F1")
    ax.set_title("F1 per emotion (all folds pooled); emotions sorted by frequency")
    fig.tight_layout()
    return fig


def prediction_distribution(runs, labels, output_path=PREDICTIONS_DIR):
    """Share of predictions per emotion for each run, next to the true share (shows label bias)."""
    out = {}
    for model, prompt in runs:
        gold, pred = pooled(model, prompt, output_path)
        if not len(gold):
            continue
        out.setdefault("true labels", pd.Series(gold).map(labels.__getitem__).value_counts(normalize=True))
        out[run_label(model, prompt)] = pd.Series(pred).map(
            lambda p: labels[p] if p >= 0 else "(no emotion found)").value_counts(normalize=True)
    return pd.DataFrame(out).fillna(0).sort_values("true labels", ascending=False).round(3)


def top_confusions(model, prompt, labels, n=10, output_path=PREDICTIONS_DIR):
    """The n most frequent (true, predicted) mistakes of a run, all folds pooled."""
    gold, pred = pooled(model, prompt, output_path)
    wrong = pd.DataFrame({"true": gold, "predicted": pred})[gold != pred]
    counts = wrong.value_counts().head(n).reset_index(name="count")
    counts["share of all mistakes"] = (counts["count"] / len(wrong)).round(3)
    name = lambda i: labels[i] if i >= 0 else "(no emotion found)"
    return counts.assign(true=counts["true"].map(name), predicted=counts["predicted"].map(name))


# ---------------------------------------------------------------- resources

def _meta_files(folder):
    for path in sorted(folder.glob("*.meta.json")):
        model, prompt, fold = path.name[:-len(".meta.json")].rsplit("_", 2)
        yield model, prompt, fold, json.loads(path.read_text())


def lora_training(pattern="lora-models*/*/meta_data.json"):
    """Fine-tuning cost per adapter folder (every lora-models* directory)."""
    rows = []
    for path in sorted(PROJECT3_DIR.glob(pattern)):
        meta = json.loads(path.read_text())
        rows.append({"output_dir": path.parent.parent.name, "run": path.parent.name,
                     "fold": meta["fold"], "r": meta["args"]["r"], "lora_alpha": meta["args"]["lora_alpha"],
                     "learning_rate": meta["args"]["learning_rate"], "epochs": meta["args"]["num_train_epochs"],
                     "train_minutes": meta["train_seconds"] / 60, "peak_gpu_mem_gb": meta["peak_gpu_mem_gb"],
                     "trainable_parameters": meta["trainable_parameters"]})
    return pd.DataFrame(rows)


def resources_table(output_path=PREDICTIONS_DIR):
    """
    Per run, summed over its folds: training time (LoRA or supervised), inference time, inference time per
    1000 comments and peak GPU memory. Prompting has no training cost.
    """
    rows = {}
    for model, prompt, fold, meta in _meta_files(output_path):
        r = rows.setdefault(run_label(model, prompt), {"train_minutes": 0.0, "inference_minutes": 0.0, "n": 0,
                                                       "peak_gpu_mem_gb": 0.0, "device": meta.get("device")})
        r["inference_minutes"] += meta["inference_seconds"] / 60
        r["n"] += meta["n"]
        r["train_minutes"] += meta.get("train_seconds", 0) / 60
        r["peak_gpu_mem_gb"] = max(r["peak_gpu_mem_gb"], meta.get("peak_gpu_mem_gb") or 0)
    lora = lora_training()
    for run, r in rows.items():
        model, prompt = run.split(" | ")
        if model.endswith("-ft-lora") and not lora.empty:
            base = model[:-len("-ft-lora")]
            tag = re.search(r"-(r\d+\S*)$", prompt)          # e.g. 0-shot-r16 -> lora-models-r16
            out_dir = f"lora-models-{tag.group(1)}" if tag else "lora-models"
            sel = lora[(lora["output_dir"] == out_dir) & lora["run"].str.startswith(base)]
            r["train_minutes"] = sel["train_minutes"].sum()
            r["peak_gpu_mem_gb"] = max(r["peak_gpu_mem_gb"], sel["peak_gpu_mem_gb"].max() if len(sel) else 0)
    table = pd.DataFrame(rows).T
    if table.empty:
        return table
    table["inference sec / 1000 comments"] = table["inference_minutes"] * 60 / table["n"] * 1000
    return table.drop(columns="n").infer_objects().round(2)


def plot_tradeoff(results, resources, metric="macro_f1"):
    """Score against total compute (training + inference, all folds), log scale."""
    score = results.groupby("run")[metric].mean()
    both = resources.join(score, how="inner")
    total = both["train_minutes"] + both["inference_minutes"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for run, x, y in zip(both.index, total, both[metric]):
        ax.scatter(x, y, color="#888888" if "supervised" in run else "#2a78d6")
        ax.annotate(run, (x, y), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="compute: training + inference minutes, all folds (log scale)", ylabel=metric.replace("_", " "))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- stress tests

def _correct(preds):
    return np.array([v["predicted_label"] == v["label"] for v in preds.values()])


def bootstrap_ci(values, n=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the mean of `values` (resampling comments)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(1)
    return np.quantile(means, [alpha / 2, 1 - alpha / 2])


def paired_stress_table(stress, fold="0", mapping=None):
    """
    For stress sets made from fold-`fold` validation comments (typos, paraphrases): per run, accuracy on the
    originals and on the changed comments, the drop with a 95% bootstrap CI (paired: the same comments), and how often
    the prediction stayed the same. `mapping` maps the stress item index to the original index (default: same index).
    """
    rows = []
    for model, prompt in all_runs(PREDICTIONS_DIR / stress):
        changed = load_predictions(PREDICTIONS_DIR / stress, model, prompt).get(fold)
        original = load_predictions(PREDICTIONS_DIR, model, prompt).get(fold)
        if changed is None or original is None:
            continue
        idx = [mapping[int(i)] if mapping else int(i) for i in changed]
        orig = [original[str(i)] for i in idx]
        c_orig = np.array([o["predicted_label"] == o["label"] for o in orig])
        c_new = _correct(changed)
        same = np.array([o["predicted_label"] == v["predicted_label"] for o, v in zip(orig, changed.values())])
        lo, hi = bootstrap_ci(c_orig.astype(float) - c_new)
        rows.append({"run": run_label(model, prompt), "n": len(idx), "accuracy original": c_orig.mean(),
                     f"accuracy {stress}": c_new.mean(), "drop": c_orig.mean() - c_new.mean(),
                     "drop 95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "same prediction": same.mean()})
    return pd.DataFrame(rows).set_index("run").sort_values("drop").round(3) if rows else pd.DataFrame()


def ood_table(fold="0"):
    """Per run: scores on the OOD tweets (6 emotions) next to its in-distribution scores on fold `fold`."""
    rows = []
    for model, prompt in all_runs(PREDICTIONS_DIR / "ood"):
        ood = evaluate_predictions(PREDICTIONS_DIR / "ood", model, prompt)
        ind = evaluate_predictions(PREDICTIONS_DIR, model, prompt).get(fold, {})
        for f, m in ood.items():
            lo, hi = bootstrap_ci(_correct(load_predictions(PREDICTIONS_DIR / "ood", model, prompt)[f]))
            rows.append({"run": run_label(model, prompt), "in-dist accuracy": ind.get("accuracy"),
                         "in-dist macro F1": ind.get("macro_f1"), "OOD accuracy": m["accuracy"],
                         "OOD accuracy 95% CI": f"[{lo:.3f}, {hi:.3f}]", "OOD macro F1": m["macro_f1"],
                         "OOD invalid rate": m["invalid_rate"]})
    return pd.DataFrame(rows).set_index("run").sort_values("OOD macro F1", ascending=False).round(3) \
        if rows else pd.DataFrame()


def paraphrase_mapping(fold=0):
    """paraphrase index -> index of the original comment in fold `fold`'s validation set, plus the pairs."""
    with open(DATA_DIR / "paraphrases" / "DipperParaphraser" / str(fold) / "paraphrases.json") as f:
        items = json.load(f)
    return {i: item["original_order_idx"] for i, item in enumerate(items)}, items


def paraphrase_quality(items):
    """
    Cheap checks of the paraphrases themselves: how much of the wording changed (word overlap), length ratio,
    and how many are empty or identical to the original. They cannot tell whether the emotion was kept:
    for that, check a sample by hand (see the notebook).
    """
    def words(s):
        return set(re.findall(r"\w+", s.lower()))

    overlap = [len(words(i["sentence"]) & words(i["paraphrased_sentence"])) /
               max(len(words(i["sentence"]) | words(i["paraphrased_sentence"])), 1) for i in items]
    ratio = [len(i["paraphrased_sentence"].split()) / max(len(i["sentence"].split()), 1) for i in items]
    return pd.Series({
        "paraphrases": len(items),
        "empty": sum(not i["paraphrased_sentence"].strip() for i in items),
        "identical to original": sum(i["paraphrased_sentence"].strip() == i["sentence"].strip() for i in items),
        "word overlap (Jaccard), mean": np.mean(overlap),
        "word overlap, share > 0.8": np.mean(np.array(overlap) > 0.8),
        "length ratio (para / orig), median": np.median(ratio),
    }).round(3)
