"""
Rebuild the test-set note text locally from the source dataset.

The repository does not redistribute MTSamples text. Layer 3 (SHAP) needs
the text, so this script pulls it from HuggingFace Hub by ID and writes it
to a git-ignored file.

    python scripts/fetch_test_text.py

Output: data/test_set_text.csv (git-ignored)
"""

import os

import pandas as pd
from datasets import load_dataset

INDEX_PATH = os.path.join("data", "test_predictions.csv")
OUT_PATH = os.path.join("data", "test_set_text.csv")
DATASET = "galileo-ai/medical_transcription_40"


def main():
    index = pd.read_csv(INDEX_PATH)
    ds = load_dataset(DATASET)
    lookup = {(split, row["id"]): row["text"] for split in ds for row in ds[split]}
    index["text"] = [lookup.get((s, i)) for s, i in zip(index["galileo_split"], index["galileo_id"])]
    missing = index["text"].isna().sum()
    index.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(index) - missing}/{len(index)} notes with text)")


if __name__ == "__main__":
    main()
