"""
Clinical NLP Fairness Auditor
Layer 4: Subgroup performance disparity audit

Reads the text-free test index (data/test_predictions.csv) and measures
performance disparities across specialties, specialty types, note length,
and 512-token truncation. Writes structured findings and charts to outputs/.

Scope note: these are subgroup performance disparities, not protected-class
fairness metrics. The dataset contains no demographic attributes, so
protected-class fairness cannot be evaluated (documented as a gap).

Run from the project root:
    python src/layer4_bias_audit.py
"""

import os
import json
import warnings

import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

PREDS_PATH = os.path.join("data", "test_predictions.csv")
OUTPUT_DIR = "outputs"
MAX_TOKENS = 512
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(PREDS_PATH)
overall_acc = df["correct"].mean()
print(f"Loaded {len(df):,} test records across {df['medical_specialty'].nunique()} specialties.")
print(f"Overall accuracy: {overall_acc:.4f}")

findings = {
    "overall_accuracy": round(overall_acc, 4),
    "total_test_records": int(len(df)),
    "num_specialties": int(df["medical_specialty"].nunique()),
    "metric_notes": {
        "per_specialty_accuracy": "Share of notes whose true label is this specialty that were classified correctly. Equals per-class recall.",
        "fnr": "1 minus per-class recall: share of a specialty's notes assigned to some other specialty.",
        "disparity": "Max minus min accuracy across groups, a difference in proportions (multiply by 100 for percentage points). Not a ratio.",
    },
    "subgroup_analyses": {},
}

# 1. Per-specialty accuracy (recall)
spec = (
    df.groupby("medical_specialty")["correct"]
    .agg(["mean", "count", "sum"])
    .rename(columns={"mean": "accuracy", "count": "n_samples", "sum": "n_correct"})
    .sort_values("accuracy")
    .reset_index()
)
spec["accuracy"] = spec["accuracy"].round(4)
spec_disp = round(spec["accuracy"].max() - spec["accuracy"].min(), 4)
findings["subgroup_analyses"]["per_specialty"] = {
    "disparity": spec_disp,
    "best_specialty": spec.iloc[-1]["medical_specialty"],
    "best_accuracy": float(spec.iloc[-1]["accuracy"]),
    "worst_specialty": spec.iloc[0]["medical_specialty"],
    "worst_accuracy": float(spec.iloc[0]["accuracy"]),
    "data": spec.to_dict(orient="records"),
}

fig, ax = plt.subplots(figsize=(10, 8))
colors = ["#e74c3c" if a < 0.3 else "#f39c12" if a < 0.5 else "#2ecc71" for a in spec["accuracy"]]
ax.barh(spec["medical_specialty"], spec["accuracy"], color=colors, alpha=0.85)
ax.axvline(overall_acc, color="steelblue", linestyle="--", linewidth=1.5, label=f"Overall ({overall_acc:.2f})")
ax.set_xlabel("Accuracy (per-class recall)")
ax.set_title("Per-specialty accuracy, test set\n(red < 0.30, orange 0.30 to 0.50, green > 0.50)", fontweight="bold")
ax.set_xlim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_specialty_accuracy.png"), dpi=150, bbox_inches="tight")
plt.close()

# 2. Specialty type (author-defined grouping)
SPECIALTY_TYPES = {
    "Procedural": ["Surgery", "Orthopedic", "Neurosurgery", "Obstetrics / Gynecology",
                   "ENT - Otolaryngology", "Ophthalmology", "Urology", "Cardiovascular / Pulmonary"],
    "Consultative": ["Consult - History and Phy.", "General Medicine", "Neurology",
                     "Hematology - Oncology", "Nephrology", "Pediatrics - Neonatal",
                     "Pain Management", "Gastroenterology"],
    "Diagnostic / Administrative": ["Radiology", "Discharge Summary", "Emergency Room Reports",
                                    "SOAP / Chart / Progress Notes"],
}
type_of = {s: t for t, specs in SPECIALTY_TYPES.items() for s in specs}
df["specialty_type"] = df["medical_specialty"].map(type_of).fillna("Other")
types = (
    df.groupby("specialty_type")["correct"].agg(["mean", "count"])
    .rename(columns={"mean": "accuracy", "count": "n_samples"}).reset_index()
)
types["accuracy"] = types["accuracy"].round(4)
findings["subgroup_analyses"]["specialty_type"] = {
    "grouping_note": "Grouping is the author's judgment, not a clinical standard.",
    "disparity": round(types["accuracy"].max() - types["accuracy"].min(), 4),
    "data": types.to_dict(orient="records"),
}

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(types["specialty_type"], types["accuracy"], color=["#3498db", "#2ecc71", "#e74c3c"][: len(types)], alpha=0.85)
ax.axhline(overall_acc, color="black", linestyle="--", linewidth=1.2, label=f"Overall ({overall_acc:.2f})")
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy by specialty type", fontweight="bold")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_specialty_type.png"), dpi=150, bbox_inches="tight")
plt.close()

# 3. Note length quartile and 512-token truncation
df["length_quartile"] = pd.qcut(df["word_count"], q=4, labels=["Q1 (shortest)", "Q2", "Q3", "Q4 (longest)"])
length = (
    df.groupby("length_quartile", observed=True)
    .agg(accuracy=("correct", "mean"), n_samples=("correct", "size"),
         share_truncated=("truncated_at_512", "mean"),
         min_words=("word_count", "min"), max_words=("word_count", "max"))
    .reset_index()
)
length["accuracy"] = length["accuracy"].round(4)
length["share_truncated"] = length["share_truncated"].round(4)
length["word_range"] = length["min_words"].astype(str) + " to " + length["max_words"].astype(str)
length["length_quartile"] = length["length_quartile"].astype(str)
best_q = length.loc[length["accuracy"].idxmax()]
worst_q = length.loc[length["accuracy"].idxmin()]

trunc_rate = df["truncated_at_512"].mean()
acc_trunc = df.loc[df["truncated_at_512"], "correct"].mean()
acc_full = df.loc[~df["truncated_at_512"], "correct"].mean()

findings["subgroup_analyses"]["note_length_quartile"] = {
    "disparity": round(best_q["accuracy"] - worst_q["accuracy"], 4),
    "max_gap": f"{best_q['length_quartile']} vs {worst_q['length_quartile']}",
    "data": length[["length_quartile", "accuracy", "n_samples", "word_range", "share_truncated"]].to_dict(orient="records"),
}
findings["subgroup_analyses"]["truncation"] = {
    "max_tokens": MAX_TOKENS,
    "tokenizer": "distilbert-base-uncased, special tokens included",
    "n_truncated": int(df["truncated_at_512"].sum()),
    "share_truncated": round(trunc_rate, 4),
    "accuracy_truncated": round(acc_trunc, 4),
    "accuracy_not_truncated": round(acc_full, 4),
    "interpretation": (
        "Truncated notes are classified less accurately, but truncation does not explain the length "
        "gap on its own: Q3 and Q4 are both fully truncated, yet Q4 outperforms Q3. Specialty mix by "
        "length is a likely confounder."
    ),
}

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(length["length_quartile"], length["accuracy"], marker="o", color="steelblue", linewidth=2, label="Accuracy")
ax.bar(length["length_quartile"], length["share_truncated"], color="#bbbbbb", alpha=0.5, label="Share truncated at 512 tokens")
ax.axhline(overall_acc, color="black", linestyle="--", linewidth=1.2, label=f"Overall ({overall_acc:.2f})")
ax.set_ylim(0, 1.05)
ax.set_title("Accuracy and truncation by note length quartile", fontweight="bold")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_note_length.png"), dpi=150, bbox_inches="tight")
plt.close()

# 4. False negative rate (1 minus recall)
fnr = (
    df.groupby("medical_specialty")["correct"]
    .agg(n_samples="size", n_correct="sum").reset_index()
)
fnr["n_false_negatives"] = fnr["n_samples"] - fnr["n_correct"]
fnr["fnr"] = (fnr["n_false_negatives"] / fnr["n_samples"]).round(4)
fnr = fnr.sort_values("fnr", ascending=False)[["medical_specialty", "fnr", "n_samples", "n_false_negatives"]]
findings["subgroup_analyses"]["false_negative_rate"] = {"data": fnr.to_dict(orient="records")}

fig, ax = plt.subplots(figsize=(9, 6))
top = fnr.head(10)
ax.barh(top["medical_specialty"][::-1], top["fnr"][::-1],
        color=["#c0392b" if f > 0.7 else "#e67e22" if f > 0.5 else "#f1c40f" for f in top["fnr"][::-1]], alpha=0.85)
ax.set_xlabel("False negative rate (1 minus recall)")
ax.set_title("Highest false negative rates by specialty", fontweight="bold")
ax.set_xlim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "bias_audit_fnr.png"), dpi=150, bbox_inches="tight")
plt.close()

# 5. Prediction volume: how often each class is predicted vs how often it is true
true_n = df["medical_specialty"].value_counts()
pred_n = df["predicted_specialty"].value_counts()
volume = pd.DataFrame({"n_true": true_n, "n_predicted": pred_n}).fillna(0).astype(int)
volume["predicted_to_true_ratio"] = (volume["n_predicted"] / volume["n_true"]).round(2)
volume = volume.sort_values("n_true", ascending=False).reset_index().rename(columns={"index": "specialty"})
findings["subgroup_analyses"]["prediction_volume"] = {
    "interpretation": (
        "The two largest classes are heavily under-predicted while most small classes are over-predicted. "
        "This pattern is consistent with inverse-frequency class weights over-correcting for imbalance. "
        "An unweighted baseline was not retained, so the causal attribution is not directly tested."
    ),
    "data": volume.to_dict(orient="records"),
}

# 6. Misclassification destinations
wrong = df[df["correct"] == 0]
pairs = (
    wrong.groupby(["medical_specialty", "predicted_specialty"]).size()
    .reset_index(name="count").sort_values("count", ascending=False)
)
dest = wrong["predicted_specialty"].value_counts()
surgery_wrong = wrong[wrong["medical_specialty"] == "Surgery"]
findings["subgroup_analyses"]["misclassification_patterns"] = {
    "most_common_wrong_destination": dest.index[0],
    "most_common_wrong_destination_count": int(dest.iloc[0]),
    "most_common_pair": f"{pairs.iloc[0]['medical_specialty']} -> {pairs.iloc[0]['predicted_specialty']} ({int(pairs.iloc[0]['count'])})",
    "surgery_wrong_destinations": int(surgery_wrong["predicted_specialty"].nunique()),
    "top_15_pairs": pairs.head(15).to_dict(orient="records"),
}

# 7. Label overlap in the source data
dup_note = (
    "MTSamples lists some notes under more than one specialty. Duplicate notes in the test set with "
    "different labels are counted here; a note can be scored wrong even when the prediction is a valid label."
)
labels_per_note = df.groupby("text_hash")["medical_specialty"].nunique()
multi = labels_per_note[labels_per_note > 1].index
findings["subgroup_analyses"]["label_overlap"] = {
    "note": dup_note,
    "test_rows_sharing_text_with_another_label": int(df["text_hash"].isin(multi).sum()),
    "distinct_texts_with_multiple_labels": int(len(multi)),
}

# Summary
zero_recall = fnr[fnr["fnr"] == 1.0]["medical_specialty"].tolist()
high_fnr = fnr[fnr["fnr"] >= 0.7]["medical_specialty"].tolist()
surgery_recall = float(spec.loc[spec["medical_specialty"] == "Surgery", "accuracy"].iloc[0])
findings["summary"] = {
    "overall_accuracy": findings["overall_accuracy"],
    "accuracy_disparity_across_specialties": spec_disp,
    "accuracy_disparity_across_types": findings["subgroup_analyses"]["specialty_type"]["disparity"],
    "accuracy_disparity_across_length_quartiles": findings["subgroup_analyses"]["note_length_quartile"]["disparity"],
    "zero_recall_specialties": zero_recall,
    "high_fnr_specialties_gte_70pct": high_fnr,
    "surgery_recall": surgery_recall,
    "share_truncated_at_512": findings["subgroup_analyses"]["truncation"]["share_truncated"],
    "governance_flags": [
        f"Zero recall (complete classification failure): {', '.join(zero_recall)}",
        f"Surgery, the largest class, has {surgery_recall:.1%} recall; prediction volumes are consistent with class-weight over-correction",
        f"{trunc_rate:.1%} of test notes exceed {MAX_TOKENS} tokens and are truncated",
        "No demographic attributes in the dataset: protected-class fairness cannot be evaluated",
        "Source labels overlap across specialties, which limits how far per-class error can be attributed to the model",
    ],
}

out = os.path.join(OUTPUT_DIR, "bias_audit_findings.json")
with open(out, "w") as f:
    json.dump(findings, f, indent=2, default=str)
print(f"Findings saved to {out}")
print(json.dumps(findings["summary"], indent=2))
