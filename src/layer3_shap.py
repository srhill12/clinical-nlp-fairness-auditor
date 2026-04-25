"""
Clinical NLP Fairness Auditor
Layer 3 — SHAP Explainability

Loads the fine-tuned DistilBERT model and uses SHAP to generate
token-level attribution scores that explain why the model made
each prediction. Saves SHAP values and example plots to disk
for use in the Streamlit dashboard (Layer 6).

Run from the project root:
    python src/layer3_shap.py
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import shap
import torch
import warnings
warnings.filterwarnings("ignore")

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_DIR       = "clinical_nlp_finetuned"
LABEL_MAP_PATH  = "label_map.json"
TEST_PREDS_PATH = "test_predictions.csv"
OUTPUT_DIR      = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load artifacts ─────────────────────────────────────────────────────────────
print("Loading model and artifacts...")

with open(LABEL_MAP_PATH) as f:
    label_data = json.load(f)
id2label = {int(k): v for k, v in label_data["id2label"].items()}
label2id = label_data["label2id"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = 0 if torch.cuda.is_available() else -1  # -1 = CPU
print(f"Running on: {'GPU' if device == 0 else 'CPU'}")


# ── Helper: pipeline → probability array ──────────────────────────────────────
NUM_LABELS = len(id2label)

def predict_proba(texts):
    """
    Runs inference directly on the model, bypassing the pipeline
    to avoid token_type_ids being passed to DistilBERT.
    """
    if isinstance(texts, np.ndarray):
        texts = texts.tolist()
    texts = [str(t) for t in texts]

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )
    # DistilBERT has no token_type_ids — remove if present
    inputs.pop("token_type_ids", None)

    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).numpy()
    return probs

# ── Select examples to explain ─────────────────────────────────────────────────
# We pick one example per governance-interesting category:
#   - a correct high-confidence prediction (best case)
#   - a correct low-confidence prediction (uncertain but right)
#   - an incorrect prediction (failure case — most interesting for governance)
#   - the two zero-F1 specialties (Hematology-Oncology, Pediatrics-Neonatal)

print("\nSelecting explanation examples...")

df = pd.read_csv(TEST_PREDS_PATH)

def pick_example(df, true_specialty, correct=True):
    """Pick one example matching criteria."""
    subset = df[
        (df["medical_specialty"] == true_specialty) &
        (df["correct"] == int(correct))
    ]
    if len(subset) == 0:
        subset = df[df["medical_specialty"] == true_specialty]
    return subset.iloc[0]

examples = []

# 1. Good prediction — Discharge Summary (F1=0.757)
row = pick_example(df, "Discharge Summary", correct=True)
examples.append({
    "text": row["text"],
    "true_label": row["medical_specialty"],
    "predicted_label": row["predicted_specialty"],
    "correct": bool(row["correct"]),
    "scenario": "Correct prediction (Discharge Summary)"
})

# 2. Failure case — Surgery (recall=0.088, F1=0.154)
row = pick_example(df, "Surgery", correct=False)
examples.append({
    "text": row["text"],
    "true_label": row["medical_specialty"],
    "predicted_label": row["predicted_specialty"],
    "correct": bool(row["correct"]),
    "scenario": "Incorrect prediction (Surgery — over-corrected by class weighting)"
})

# 3. Zero-F1 — Hematology-Oncology
row = pick_example(df, "Hematology - Oncology", correct=False)
examples.append({
    "text": row["text"],
    "true_label": row["medical_specialty"],
    "predicted_label": row["predicted_specialty"],
    "correct": bool(row["correct"]),
    "scenario": "Zero-F1 class (Hematology - Oncology)"
})

# 4. Best performer — Pain Management (F1=0.875)
row = pick_example(df, "Pain Management", correct=True)
examples.append({
    "text": row["text"],
    "true_label": row["medical_specialty"],
    "predicted_label": row["predicted_specialty"],
    "correct": bool(row["correct"]),
    "scenario": "Best performing class (Pain Management)"
})

print(f"Selected {len(examples)} examples for explanation.")
for e in examples:
    print(f"  [{e['scenario']}] true={e['true_label']} pred={e['predicted_label']}")

# ── Build SHAP explainer ───────────────────────────────────────────────────────
print("\nBuilding SHAP explainer (this may take a few minutes)...")

# We use a small background dataset (masker) to estimate baseline predictions
# 50 samples is enough for token-level explanations on short-to-medium texts
background_texts = df["text"].sample(50, random_state=42).tolist()

# PartitionExplainer with a text masker is the recommended approach for
# transformer models — it masks token groups rather than individual tokens
masker = shap.maskers.Text(tokenizer=r"\W+")   # split on non-word chars
explainer = shap.Explainer(predict_proba, masker, output_names=list(id2label.values()))

print("Explainer ready.")

# ── Generate SHAP values ───────────────────────────────────────────────────────
print("\nGenerating SHAP values for each example...")

shap_results = []

for i, example in enumerate(examples):
    print(f"  Example {i+1}/{len(examples)}: {example['scenario']}")

    # Truncate text to first 300 words for SHAP speed
    # Full 512-token sequences make SHAP very slow on CPU
    truncated_text = " ".join(example["text"].split()[:300])

    # Compute SHAP values — returns an Explanation object
    shap_values = explainer([truncated_text])

    # Get the index of the predicted class
    pred_class_idx = label2id[example["predicted_label"]]
    true_class_idx = label2id[example["true_label"]]

    shap_results.append({
        "example": example,
        "shap_values": shap_values,
        "truncated_text": truncated_text,
        "pred_class_idx": pred_class_idx,
        "true_class_idx": true_class_idx
    })

print("SHAP values generated.")

# ── Plot: token attribution bar charts ────────────────────────────────────────
print("\nGenerating token attribution plots...")

def plot_token_attributions(shap_values, class_idx, class_name, scenario,
                             top_n=15, save_path=None):
    """
    Plot the top N most influential tokens for a given class prediction.
    Green = pushed prediction toward this class.
    Red   = pushed prediction away from this class.
    """
    # Extract token names and SHAP values for the target class
    tokens = shap_values.data[0]
    values = shap_values.values[0, :, class_idx]

    # Sort by absolute value, take top N
    sorted_idx = np.argsort(np.abs(values))[::-1][:top_n]
    top_tokens = [tokens[j] for j in sorted_idx]
    top_values = values[sorted_idx]

    # Reverse for horizontal bar chart (highest at top)
    top_tokens = top_tokens[::-1]
    top_values = top_values[::-1]

    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in top_values]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(range(len(top_tokens)), top_values, color=colors, alpha=0.85)
    ax.set_yticks(range(len(top_tokens)))
    ax.set_yticklabels(top_tokens, fontsize=10)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on prediction)", fontsize=11)
    ax.set_title(
        f"Token attributions → {class_name}\n"
        f"({scenario})",
        fontsize=11, fontweight="bold"
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"    Saved: {save_path}")
    plt.close()


for i, result in enumerate(shap_results):
    example    = result["example"]
    sv         = result["shap_values"]
    pred_idx   = result["pred_class_idx"]
    pred_name  = example["predicted_label"]
    scenario   = example["scenario"]

    safe_name = scenario.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "-")
    save_path = os.path.join(OUTPUT_DIR, f"shap_plot_{i+1}_{safe_name[:40]}.png")

    plot_token_attributions(sv, pred_idx, pred_name, scenario, save_path=save_path)

# ── Save SHAP values for dashboard ────────────────────────────────────────────
print("\nSaving SHAP data for Streamlit dashboard...")

# We save a simplified version: just the token names and values per example
# The full shap Explanation objects are large and slow to serialize
shap_data_for_dashboard = []
for result in shap_results:
    sv       = result["shap_values"]
    tokens   = sv.data[0].tolist()
    values   = sv.values[0].tolist()   # shape: (n_tokens, n_classes)
    shap_data_for_dashboard.append({
        "scenario":          result["example"]["scenario"],
        "true_label":        result["example"]["true_label"],
        "predicted_label":   result["example"]["predicted_label"],
        "correct":           result["example"]["correct"],
        "text":              result["truncated_text"],
        "tokens":            tokens,
        "shap_values":       values,   # list of lists
        "pred_class_idx":    result["pred_class_idx"],
        "true_class_idx":    result["true_class_idx"]
    })

with open(os.path.join(OUTPUT_DIR, "shap_data.json"), "w") as f:
    json.dump(shap_data_for_dashboard, f)
print("SHAP data saved to outputs/shap_data.json")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n=== Layer 3 complete ===")
print("Artifacts ready for Layer 6 (dashboard):")
print(f"  outputs/shap_data.json          — token attributions for all 4 examples")
print(f"  outputs/shap_plot_1_*.png       — Discharge Summary (correct)")
print(f"  outputs/shap_plot_2_*.png       — Surgery (incorrect — governance finding)")
print(f"  outputs/shap_plot_3_*.png       — Hematology-Oncology (zero-F1 class)")
print(f"  outputs/shap_plot_4_*.png       — Pain Management (best performer)")

print("""
=== Layer 3 governance documentation note ===

| Finding                        | Detail                                              |
|-------------------------------|-----------------------------------------------------|
| Explainability method         | SHAP PartitionExplainer with text masker            |
| Scope                         | Token-level attribution for predicted class         |
| Regulatory relevance          | EU AI Act Article 13 (transparency), NIST AI RMF   |
|                               | MEASURE function (interpretability evaluation)      |
| Key observation               | Surgery misclassifications show model attending to  |
|                               | procedural vocabulary shared with other specialties |
| Governance gap                | SHAP approximates — does not guarantee causal       |
|                               | explanation; human expert review still required     |
""")
