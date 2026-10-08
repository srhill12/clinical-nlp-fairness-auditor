"""
Build a text-free test index so the audit stays reproducible without
redistributing MTSamples text.

Run ONCE, from the project root, while the original test_predictions.csv
(with its text column) is still present:

    python scripts/build_test_index.py

Inputs:
    test_predictions.csv      original predictions, includes note text
    galileo-ai/medical_transcription_40 (downloaded from HuggingFace Hub)

Output:
    data/test_predictions.csv one row per test note, no text:
        galileo_id, galileo_split, medical_specialty, label,
        predicted_label, predicted_specialty, correct,
        word_count, token_count, truncated_at_512, text_hash

token_count uses the distilbert-base-uncased tokenizer with special tokens,
the same configuration the model saw at inference (max_length=512).
"""

import hashlib
import os
import sys
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

SRC_PATH = "test_predictions.csv"
OUT_PATH = os.path.join("data", "test_predictions.csv")
DATASET = "galileo-ai/medical_transcription_40"
MAX_TOKENS = 512


def norm(text):
    return " ".join(str(text).split())


def main():
    if not os.path.exists(SRC_PATH):
        sys.exit(f"{SRC_PATH} not found. Run this before removing the text file.")

    preds = pd.read_csv(SRC_PATH)

    # Index every row of the source dataset by normalized text
    ds = load_dataset(DATASET)
    by_text = defaultdict(list)
    for split in ds:
        names = ds[split].features["label"].names
        for row in ds[split]:
            by_text[norm(row["text"])].append(
                {"id": row["id"], "split": split, "label_name": names[row["label"]].strip()}
            )

    used = set()
    ids, splits = [], []
    for _, r in preds.iterrows():
        candidates = [c for c in by_text.get(norm(r["text"]), []) if (c["split"], c["id"]) not in used]
        # Prefer the candidate whose source label matches (MTSamples cross-lists notes)
        same_label = [c for c in candidates if c["label_name"] == r["medical_specialty"].strip()]
        pick = (same_label or candidates or [None])[0]
        if pick is None:
            ids.append(None)
            splits.append(None)
            continue
        used.add((pick["split"], pick["id"]))
        ids.append(pick["id"])
        splits.append(pick["split"])

    preds.insert(0, "galileo_split", splits)
    preds.insert(0, "galileo_id", ids)

    unmatched = preds["galileo_id"].isna().sum()
    if unmatched:
        print(f"WARNING: {unmatched} notes could not be matched to {DATASET}.")

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    texts = preds["text"].fillna("")
    preds["word_count"] = texts.str.split().str.len()
    preds["token_count"] = [len(tok(t, add_special_tokens=True)["input_ids"]) for t in texts]
    preds["truncated_at_512"] = preds["token_count"] > MAX_TOKENS
    # Hash only, so duplicate notes can be detected without storing text
    preds["text_hash"] = [hashlib.sha1(norm(t).encode()).hexdigest()[:16] for t in texts]

    os.makedirs("data", exist_ok=True)
    preds.drop(columns=["text"]).to_csv(OUT_PATH, index=False)

    n = len(preds)
    t = int(preds["truncated_at_512"].sum())
    print(f"Wrote {OUT_PATH}: {n} rows, {n - unmatched} matched to source IDs")
    print(f"Notes exceeding {MAX_TOKENS} tokens: {t}/{n} ({t / n:.1%})")


if __name__ == "__main__":
    main()
