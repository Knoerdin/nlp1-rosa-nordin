"""
Paraphrase a sample of one fold's validation comments with DIPPER, for the paraphrase-robustness experiment.
Adapted from the course's part3/utils/paraphrase.py. Needs a big GPU (DIPPER-XXL is 11B parameters, ~22GB in fp16).

Differences from the course script: classes with fewer than --num_samples_per_class validation examples
(e.g. grief, pride) are taken whole instead of crashing, and the NLTK sentence tokenizer is downloaded if missing.

Writes <output_path>/DipperParaphraser/<fold>/paraphrases.json, paraphrases_for_generation.pkl and metadata.json.
"""
import argparse
import json
import os
import pickle
import random
import time

import nltk
import torch
from nltk.tokenize import sent_tokenize
from transformers import T5ForConditionalGeneration, T5Tokenizer

# On Snellius, point NLTK_DATA to a folder outside your home directory if the home quota is full
if os.environ.get("NLTK_DATA") and os.environ["NLTK_DATA"] not in nltk.data.path:
    nltk.data.path.insert(0, os.environ["NLTK_DATA"])


# The DipperParaphraser class is the authors' suggested way to use their model, as in the course code.
# See https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl
class DipperParaphraser(object):
    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", verbose=True):
        time1 = time.time()
        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        self.model = T5ForConditionalGeneration.from_pretrained(model, device_map="auto", dtype=torch.float16)
        if verbose:
            print(f"{model} model loaded in {time.time() - time1}")
        self.model.eval()

    def paraphrase(self, input_text, lex_diversity, order_diversity, prefix="", sent_interval=3, **kwargs):
        """lex_diversity / order_diversity: multiples of 20 from 0 (no change) to 100 (maximum diversity)."""
        assert lex_diversity in [0, 20, 40, 60, 80, 100], "Lexical diversity must be one of 0, 20, 40, 60, 80, 100."
        assert order_diversity in [0, 20, 40, 60, 80, 100], "Order diversity must be one of 0, 20, 40, 60, 80, 100."

        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)

        input_text = " ".join(input_text.split())
        sentences = sent_tokenize(input_text)
        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        for sent_idx in range(0, len(sentences), sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + sent_interval])
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"

            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.to(self.model.device) for k, v in final_input.items()}

            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--input_path", default="projects/project3/data/cross_validation_sets.pkl")
    parser.add_argument("--output_path", default="projects/project3/data/paraphrases")
    parser.add_argument("--lex_diversity", type=int, default=40)
    parser.add_argument("--order_diversity", type=int, default=20)
    parser.add_argument("--top_p", type=float, default=0.75)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--num_samples_per_class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", download_dir=os.environ.get("NLTK_DATA"))

    output_path = os.path.join(args.output_path, "DipperParaphraser", str(args.fold))
    os.makedirs(output_path, exist_ok=True)

    with open(args.input_path, "rb") as f:
        validation = pickle.load(f)[0][args.fold]["validation"]

    # Sample up to num_samples_per_class comments of every class
    rng = random.Random(args.seed)
    sample = []
    for label in sorted({label for _, label in validation}):
        idx_class = [i for i, (_, l) in enumerate(validation) if l == label]
        sample += rng.sample(idx_class, min(args.num_samples_per_class, len(idx_class)))
    print(f"paraphrasing {len(sample)} comments")

    dp = DipperParaphraser()
    paraphrases, gen_text = [], []

    def save():
        with open(f"{output_path}/paraphrases.json", "w") as f:
            json.dump(paraphrases, f, indent=2)
        with open(f"{output_path}/paraphrases_for_generation.pkl", "wb") as f:
            pickle.dump(gen_text, f)

    for n, idx in enumerate(sample, start=1):
        sentence, label = validation[idx]
        paraphrased = dp.paraphrase(sentence, lex_diversity=args.lex_diversity, order_diversity=args.order_diversity,
                                    do_sample=True, top_p=args.top_p, top_k=args.top_k, max_length=args.max_length)
        paraphrases.append({"sentence": sentence, "paraphrased_sentence": paraphrased, "label": label,
                            "original_order_idx": idx})
        gen_text.append((paraphrased, label))
        if n % 100 == 0:
            print(f"{n}/{len(sample)}", flush=True)
            save()
    save()

    with open(f"{output_path}/metadata.json", "w") as f:
        json.dump({**vars(args), "paraphrase_model": "DipperParaphraser", "num_paraphrased": len(sample)}, f, indent=2)


if __name__ == "__main__":
    main()
