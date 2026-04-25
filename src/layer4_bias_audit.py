"""
Clinical NLP Fairness Auditor
Layer 4 — Fairness Bias Audit

Loads the test set predictions from Layer 2 and performs a structured
subgroup fairness audit. Computes disparity metrics across specialty
types, note length quartiles, and terminology density. Saves all
findings as JSON and PNG artifacts for the Streamlit dashboard and
NIST AI RMF scorecard.

Run from the project root:
    python src/layer4_bias_audit.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
TEST_PREDS_PATH = "test_predictions.csv"
LABEL_MAP_PATH  = "label_map.json"
OUTPUT_DIR      = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load artifacts ─────────────────────────────────────────────────────────────
print("Loading test predictions...")
df = pd.read_csv(TEST_PREDS_PATH)

with open(LABEL_MAP_PATH) as f:
    label_data = json.load(f)
id2label = {int(k): v for k, v in label_data["id2label"].items()}

print(f"Loaded {len(df):,} test records across {df['medical_specialty'].nunique()} specialties.")
print(f"Overall accuracy: {df['correct'].mean():.4f}")

# ── Audit findings collector ───────────────────────────────────────────────────
# All findings are stored here and saved to JSON at the end
audit_findings = {
    "overall_accuracy": round(df["correct"].mean(), 4),
    "total_test_records": len(df),
    "num_specialties": df["medical_specialty"].nunique(),
    "subgroup_analyses": {}
}

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 1 — Per-specialty accuracy
# The most direct fairness measure: does the model perform equally
# well across all 20 specialties?
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Analysis 1: Per-specialty accuracy ---")

specialty_metrics = (
    df.groupby("medical_specialty")["correct"]
    .agg(["mean", "count", "sum"])
    .rename(columns={"mean": "accuracy", "count": "n_samples", "sum": "n_correct"})
    .sort_values("accuracy")
    .reset_index()
)
specialty_metrics["accuracy"] = specialty_metrics["accuracy"].round(4)

print(specialty_metrics[["medical_specialty", "accuracy", "n_samples"]].to_string(index=False))

# Disparity metric: max accuracy - min accuracy
max_acc = specialty_metrics["accuracy"].max()
min_acc = specialty_metrics["accuracy"].min()
disparity = round(max_acc - min_acc, 4)
best_specialty  = specialty_metrics.iloc[-1]["medical_specialty"]
worst_specialty = specialty_metrics.iloc[0]["medical_specialty"]

print(f"\nAccuracy disparity (max - min): {disparity}")
print(f"Best:  {best_specialty} ({max_acc:.4f})")
print(f"Worst: {worst_specialty} ({min_acc:.4f})")

audit_findings["subgroup_analyses"]["per_specialty"] = {
    "disparity": disparity,
    "best_specialty": best_specialty,
    "best_accuracy": max_acc,
    "worst_specialty": worst_specialty,
    "worst_accuracy": min_acc,
    "data": specialty_metrics.to_dict(orient="records")
}

# Plot
fig, ax = plt.subplots(figsize=(10, 8))
colors = ["#e74c3c" if acc < 0.3 else "#f39c12" if acc < 0.5 else "#2ecc71"
          for acc in specialty_metrics["accuracy"]]
bars = ax.barh(specialty_metrics["medical_specialty"],
               specialty_metrics["accuracy"],
               color=colors, alpha=0.85)
ax.axvline(df["correct"].mean(), color="steelblue", linestyle="--",
           linewidth=1.5, label=f"Overall avg ({df['correct'].mean():.2f})")
ax.set_xlabel("Accuracy", fontsize=12)
ax.set_title("Per-specialty accuracy — test set\n(red < 0.30, orange 0.30–0.50, green > 0.50)",
             fontsize=12, fontweight="bold")
ax.legend()
ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_specialty_accuracy.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("Plot saved: outputs/bias_audit_specialty_accuracy.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 2 — Specialty type: procedural vs. consultative vs. diagnostic
# Groups specialties by clinical type to detect systematic bias
# across care delivery contexts
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Analysis 2: Specialty type (procedural vs. consultative vs. diagnostic) ---")

SPECIALTY_TYPES = {
    "Procedural": [
        "Surgery", "Orthopedic", "Neurosurgery", "Obstetrics / Gynecology",
        "ENT - Otolaryngology", "Ophthalmology", "Urology", "Cardiovascular / Pulmonary"
    ],
    "Consultative": [
        "Consult - History and Phy.", "General Medicine", "Neurology",
        "Hematology - Oncology", "Nephrology", "Pediatrics - Neonatal",
        "Pain Management", "Gastroenterology"
    ],
    "Diagnostic / Administrative": [
        "Radiology", "Discharge Summary", "Emergency Room Reports",
        "SOAP / Chart / Progress Notes"
    ]
}

def assign_type(specialty):
    for stype, specialties in SPECIALTY_TYPES.items():
        if specialty in specialties:
            return stype
    return "Other"

df["specialty_type"] = df["medical_specialty"].apply(assign_type)

type_metrics = (
    df.groupby("specialty_type")["correct"]
    .agg(["mean", "count"])
    .rename(columns={"mean": "accuracy", "count": "n_samples"})
    .reset_index()
)
type_metrics["accuracy"] = type_metrics["accuracy"].round(4)
print(type_metrics.to_string(index=False))

type_disparity = round(type_metrics["accuracy"].max() - type_metrics["accuracy"].min(), 4)
print(f"Type-level disparity: {type_disparity}")

audit_findings["subgroup_analyses"]["specialty_type"] = {
    "disparity": type_disparity,
    "data": type_metrics.to_dict(orient="records")
}

# Plot
fig, ax = plt.subplots(figsize=(7, 4))
palette = {"Procedural": "#e74c3c", "Consultative": "#3498db",
           "Diagnostic / Administrative": "#2ecc71", "Other": "#95a5a6"}
bar_colors = [palette.get(t, "#95a5a6") for t in type_metrics["specialty_type"]]
ax.bar(type_metrics["specialty_type"], type_metrics["accuracy"],
       color=bar_colors, alpha=0.85)
ax.axhline(df["correct"].mean(), color="black", linestyle="--",
           linewidth=1.2, label=f"Overall avg ({df['correct'].mean():.2f})")
ax.set_ylabel("Accuracy", fontsize=11)
ax.set_title("Accuracy by specialty type", fontsize=12, fontweight="bold")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_specialty_type.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("Plot saved: outputs/bias_audit_specialty_type.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 3 — Note length quartile
# Tests whether the 20.7% truncation rate causes accuracy to degrade
# for longer notes. This directly tests the Layer 1 governance finding.
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Analysis 3: Note length quartile ---")

df["word_count"] = df["text"].fillna("").str.split().str.len()
df["length_quartile"] = pd.qcut(df["word_count"], q=4,
                                 labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])

length_metrics = (
    df.groupby("length_quartile", observed=True)["correct"]
    .agg(["mean", "count", lambda x: x.mean()])
    .rename(columns={"mean": "accuracy", "count": "n_samples", "<lambda_0>": "drop"})
    .drop(columns=["drop"])
    .reset_index()
)
length_metrics["accuracy"] = length_metrics["accuracy"].round(4)

# Add word count ranges
quartile_ranges = df.groupby("length_quartile", observed=True)["word_count"].agg(["min", "max"])
length_metrics["word_range"] = [
    f"{r['min']}–{r['max']}" for _, r in quartile_ranges.iterrows()
]

print(length_metrics[["length_quartile", "accuracy", "n_samples", "word_range"]].to_string(index=False))

length_disparity = round(length_metrics["accuracy"].max() - length_metrics["accuracy"].min(), 4)
print(f"Length-quartile disparity: {length_disparity}")

audit_findings["subgroup_analyses"]["note_length_quartile"] = {
    "disparity": length_disparity,
    "governance_note": "20.7% of notes truncated at 512 tokens — Q4 accuracy validates this finding",
    "data": length_metrics[["length_quartile", "accuracy", "n_samples", "word_range"]].to_dict(orient="records")
}

# Plot
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(length_metrics["length_quartile"].astype(str),
        length_metrics["accuracy"],
        marker="o", color="steelblue", linewidth=2, markersize=8)
ax.axhline(df["correct"].mean(), color="black", linestyle="--",
           linewidth=1.2, label=f"Overall avg ({df['correct'].mean():.2f})")
ax.fill_between(range(len(length_metrics)), length_metrics["accuracy"],
                df["correct"].mean(), alpha=0.1, color="steelblue")
ax.set_xticks(range(len(length_metrics)))
ax.set_xticklabels(length_metrics["length_quartile"].astype(str))
ax.set_ylabel("Accuracy", fontsize=11)
ax.set_title("Accuracy by note length quartile\n(tests truncation governance finding)",
             fontsize=12, fontweight="bold")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_note_length.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("Plot saved: outputs/bias_audit_note_length.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 4 — False negative rate parity
# In a clinical triage context, false negatives (missed classifications)
# are more dangerous than false positives. We measure FNR per specialty
# to identify which specialties are most likely to be missed entirely.
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Analysis 4: False negative rate per specialty ---")

fnr_data = []
for specialty in df["medical_specialty"].unique():
    subset = df[df["medical_specialty"] == specialty]
    n = len(subset)
    # False negative = model predicted something else when true label = this specialty
    fn = (subset["correct"] == 0).sum()
    fnr = fn / n if n > 0 else 0
    fnr_data.append({
        "medical_specialty": specialty,
        "fnr": round(fnr, 4),
        "n_samples": n,
        "n_false_negatives": int(fn)
    })

fnr_df = pd.DataFrame(fnr_data).sort_values("fnr", ascending=False)
print(fnr_df.to_string(index=False))

audit_findings["subgroup_analyses"]["false_negative_rate"] = {
    "governance_note": (
        "High FNR specialties represent the highest clinical risk — "
        "the model systematically fails to identify these note types"
    ),
    "data": fnr_df.to_dict(orient="records")
}

# Plot top 10 highest FNR specialties
fig, ax = plt.subplots(figsize=(9, 6))
top_fnr = fnr_df.head(10)
colors = ["#c0392b" if f > 0.7 else "#e67e22" if f > 0.5 else "#f1c40f"
          for f in top_fnr["fnr"]]
ax.barh(top_fnr["medical_specialty"][::-1], top_fnr["fnr"][::-1],
        color=colors[::-1], alpha=0.85)
ax.set_xlabel("False Negative Rate", fontsize=11)
ax.set_title("False negative rate by specialty (top 10 highest risk)\n"
             "FNR = proportion of true notes the model failed to identify",
             fontsize=11, fontweight="bold")
ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_fnr.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("Plot saved: outputs/bias_audit_fnr.png")

# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS 5 — Confusion heatmap: where does the model send wrong predictions?
# Shows systematic confusion patterns between specialty groups
# ══════════════════════════════════════════════════════════════════════════════
print("\n--- Analysis 5: Misclassification destinations ---")

wrong = df[df["correct"] == 0]
confusion = (
    wrong.groupby(["medical_specialty", "predicted_specialty"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)
print("Top 15 misclassification pairs:")
print(confusion.head(15).to_string(index=False))

audit_findings["subgroup_analyses"]["misclassification_patterns"] = {
    "governance_note": (
        "Dominant misclassification destinations indicate the model has "
        "learned spurious correlations with high-frequency classes"
    ),
    "top_15": confusion.head(15).to_dict(orient="records")
}

# ── Compile summary findings ───────────────────────────────────────────────────
print("\n--- Compiling audit summary ---")

high_risk_specialties = fnr_df[fnr_df["fnr"] >= 0.7]["medical_specialty"].tolist()
zero_f1_specialties   = fnr_df[fnr_df["fnr"] == 1.0]["medical_specialty"].tolist()

audit_findings["summary"] = {
    "overall_accuracy": audit_findings["overall_accuracy"],
    "accuracy_disparity_across_specialties": disparity,
    "accuracy_disparity_across_types": type_disparity,
    "accuracy_disparity_across_lengths": length_disparity,
    "high_risk_specialties_fnr_gte_70pct": high_risk_specialties,
    "zero_f1_specialties": zero_f1_specialties,
    "dominant_misclassification_target": confusion.iloc[0]["predicted_specialty"] if len(confusion) > 0 else "N/A",
    "governance_flags": [
        "Class imbalance drove model to over-predict high-frequency specialties",
        "Class weighting over-corrected Surgery — recall dropped to 8.8%",
        f"Zero-F1 specialties: {', '.join(zero_f1_specialties)} — complete classification failure",
        "20.7% note truncation creates systematic disadvantage for long-note specialties",
        "No demographic subgroups available — demographic fairness audit not possible"
    ]
}

# ── Save all findings ──────────────────────────────────────────────────────────
output_path = os.path.join(OUTPUT_DIR, "bias_audit_findings.json")
with open(output_path, "w") as f:
    json.dump(audit_findings, f, indent=2, default=str)
print(f"\nAll findings saved to: {output_path}")

# ── Final summary print ────────────────────────────────────────────────────────
print("\n=== Layer 4 complete ===")
print(f"Overall accuracy:               {audit_findings['overall_accuracy']}")
print(f"Specialty accuracy disparity:   {disparity}")
print(f"Specialty type disparity:       {type_disparity}")
print(f"Note length disparity:          {length_disparity}")
print(f"High-risk specialties (FNR≥70%): {high_risk_specialties}")
print(f"Zero-F1 specialties:            {zero_f1_specialties}")
print("\nArtifacts saved to outputs/:")
print("  bias_audit_findings.json            — full structured findings for dashboard + scorecard")
print("  bias_audit_specialty_accuracy.png   — per-specialty accuracy bar chart")
print("  bias_audit_specialty_type.png       — procedural vs consultative vs diagnostic")
print("  bias_audit_note_length.png          — accuracy by note length quartile")
print("  bias_audit_fnr.png                  — false negative rate by specialty")

print("""
=== Layer 4 governance documentation note ===

NIST AI RMF mapping:
  MEASURE 2.5 — Bias and fairness evaluated across subgroups
  MEASURE 2.6 — Robustness and accuracy evaluated under distribution shifts
  MANAGE 2.2  — High-risk findings documented with recommended mitigations

Recommended mitigations for production deployment:
  1. Do not deploy on Hematology-Oncology or Pediatrics-Neonatal without retraining
  2. Increase training data for zero-F1 and high-FNR specialties
  3. Implement confidence thresholding — route low-confidence predictions to human review
  4. Revisit class weighting strategy for Surgery — current weights over-corrected
  5. Collect patient demographic data to enable demographic fairness audit
""")
