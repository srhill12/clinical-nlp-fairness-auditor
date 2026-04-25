"""
Clinical NLP Fairness Auditor
Layer 5 — NIST AI RMF Scorecard & Model Card Generator

Loads all prior layer artifacts and generates two governance documents:
  1. A structured NIST AI RMF scorecard (JSON + markdown)
  2. A HuggingFace-format model card (markdown)

Both documents are saved to outputs/ for use in the Streamlit dashboard
and for publishing to GitHub and HuggingFace Hub.

Run from the project root:
    python src/layer5_governance.py
"""

import os
import json
import datetime
import warnings
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
LABEL_MAP_PATH      = "label_map.json"
TEST_METRICS_PATH   = "test_metrics.json"
BIAS_FINDINGS_PATH  = "outputs/bias_audit_findings.json"
CLASS_REPORT_PATH   = "classification_report.txt"
OUTPUT_DIR          = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load artifacts ─────────────────────────────────────────────────────────────
print("Loading artifacts from Layers 1–4...")

with open(LABEL_MAP_PATH) as f:
    label_data = json.load(f)
id2label = {int(k): v for k, v in label_data["id2label"].items()}

with open(TEST_METRICS_PATH) as f:
    test_metrics = json.load(f)

with open(BIAS_FINDINGS_PATH) as f:
    bias_findings = json.load(f)

with open(CLASS_REPORT_PATH) as f:
    class_report_text = f.read()

TODAY = datetime.date.today().isoformat()
NUM_CLASSES = len(id2label)
SPECIALTIES = list(id2label.values())

summary = bias_findings["summary"]
zero_f1 = summary["zero_f1_specialties"]
high_risk = summary["high_risk_specialties_fnr_gte_70pct"]

print("Artifacts loaded.")

# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENT 1 — NIST AI RMF SCORECARD
# Structured against the four RMF functions:
#   GOVERN — Policies, roles, accountability
#   MAP    — Context, stakeholders, potential harms
#   MEASURE — Bias, fairness, explainability, performance
#   MANAGE  — Risk treatment, mitigations, deployment gates
# ══════════════════════════════════════════════════════════════════════════════
print("\nGenerating NIST AI RMF scorecard...")

scorecard = {
    "document_type": "NIST AI RMF Scorecard",
    "project": "Clinical NLP Fairness Auditor",
    "author": "Steven Hill",
    "date": TODAY,
    "framework_version": "NIST AI RMF 1.0 (January 2023)",
    "functions": {

        "GOVERN": {
            "description": (
                "Establishes organizational context, policies, roles, and "
                "accountability structures for responsible AI development."
            ),
            "subcategories": {
                "GOVERN-1.1": {
                    "title": "Policies and accountability",
                    "status": "PARTIAL",
                    "evidence": (
                        "Project developed by a single researcher (Steven Hill) as a "
                        "portfolio and educational artifact. No formal organizational AI "
                        "policy exists in this context. In a production setting, governance "
                        "policy would need to define ownership, escalation paths, and "
                        "approval gates before deployment."
                    )
                },
                "GOVERN-1.2": {
                    "title": "Roles and responsibilities",
                    "status": "PARTIAL",
                    "evidence": (
                        "Researcher performed all roles: data engineer, ML engineer, "
                        "fairness auditor, and governance documentarian. A production "
                        "deployment would require separation of these roles and independent "
                        "audit sign-off."
                    )
                },
                "GOVERN-4.1": {
                    "title": "Organizational risk tolerance",
                    "status": "DOCUMENTED",
                    "evidence": (
                        "Risk tolerance explicitly set to NOT DEPLOY for specialties with "
                        f"zero F1: {', '.join(zero_f1)}. High-FNR specialties "
                        f"({', '.join(high_risk)}) flagged as requiring human oversight "
                        "before any production use."
                    )
                }
            }
        },

        "MAP": {
            "description": (
                "Identifies the AI system's context, intended use, stakeholders, "
                "and potential harms before development and deployment."
            ),
            "subcategories": {
                "MAP-1.1": {
                    "title": "Intended use",
                    "status": "DOCUMENTED",
                    "evidence": (
                        "System is designed to classify clinical transcription notes by "
                        "medical specialty. Intended use: administrative routing and "
                        "triage support in healthcare settings. NOT intended for: "
                        "clinical diagnosis, treatment decisions, or autonomous patient care."
                    )
                },
                "MAP-1.5": {
                    "title": "Stakeholders and affected populations",
                    "status": "DOCUMENTED",
                    "evidence": (
                        "Primary stakeholders: healthcare administrators, clinical "
                        "informatics teams. Affected populations: patients whose records "
                        "are classified, clinicians whose notes are processed. "
                        "Vulnerable populations: pediatric and oncology patients, whose "
                        "specialties show zero-F1 classification failure."
                    )
                },
                "MAP-2.1": {
                    "title": "Potential harms",
                    "status": "DOCUMENTED",
                    "evidence": (
                        "Identified harms: (1) Misrouted clinical notes causing delayed "
                        "specialist referral. (2) Zero-F1 failure in Hematology-Oncology "
                        "and Pediatrics could cause complete miss of notes requiring "
                        "urgent specialist attention. (3) 20.7% truncation rate "
                        "systematically disadvantages long-note specialties. "
                        "(4) Absence of demographic data prevents evaluation of "
                        "disparate impact on protected groups."
                    )
                },
                "MAP-3.5": {
                    "title": "Data provenance and limitations",
                    "status": "DOCUMENTED",
                    "evidence": (
                        "Training data: MTSamples public transcription dataset "
                        "(4,087 notes after filtering, 20 specialties). Source: "
                        "mtsamples.com via HuggingFace Hub (galileo-ai/medical_transcription_40). "
                        "Limitations: (1) Not drawn from live EHR systems — may not "
                        "generalize to real clinical workflows. (2) No patient demographics. "
                        "(3) Class imbalance: Surgery = 24% of dataset. "
                        "(4) 20.7% of notes truncated at 512 tokens."
                    )
                }
            }
        },

        "MEASURE": {
            "description": (
                "Analyzes and assesses AI risks using quantitative and qualitative "
                "methods, including bias, fairness, explainability, and performance."
            ),
            "subcategories": {
                "MEASURE-1.1": {
                    "title": "Overall performance",
                    "status": "COMPLETED",
                    "evidence": {
                        "test_accuracy": test_metrics["test_accuracy"],
                        "test_macro_f1": test_metrics["test_macro_f1"],
                        "test_set_size": bias_findings["total_test_records"],
                        "evaluation_method": "Held-out test set (15% stratified split)"
                    }
                },
                "MEASURE-2.2": {
                    "title": "Explainability",
                    "status": "COMPLETED",
                    "evidence": (
                        "SHAP PartitionExplainer applied to 4 representative examples: "
                        "correct prediction, incorrect prediction, zero-F1 class, and "
                        "best-performing class. Token-level attribution plots generated "
                        "and saved. Key finding: Surgery misclassifications show model "
                        "attending to procedural vocabulary shared across specialties."
                    )
                },
                "MEASURE-2.5": {
                    "title": "Bias and fairness — subgroup analysis",
                    "status": "COMPLETED",
                    "evidence": {
                        "specialty_accuracy_disparity": summary["accuracy_disparity_across_specialties"],
                        "specialty_type_disparity": summary["accuracy_disparity_across_types"],
                        "note_length_disparity": summary["accuracy_disparity_across_lengths"],
                        "zero_f1_specialties": zero_f1,
                        "high_fnr_specialties": high_risk,
                        "demographic_fairness": "NOT POSSIBLE — no demographic data in dataset"
                    }
                },
                "MEASURE-2.6": {
                    "title": "Robustness — distribution analysis",
                    "status": "COMPLETED",
                    "evidence": (
                        "Note length quartile analysis confirms accuracy degrades for "
                        "medium-length notes (Q3: 0.261 vs Q1: 0.584). Truncation at "
                        "512 tokens identified as a systematic robustness failure for "
                        "longer clinical notes."
                    )
                }
            }
        },

        "MANAGE": {
            "description": (
                "Treats, responds to, and monitors AI risks based on MEASURE findings. "
                "Prioritizes mitigations and establishes deployment gates."
            ),
            "subcategories": {
                "MANAGE-1.1": {
                    "title": "Risk prioritization",
                    "status": "COMPLETED",
                    "evidence": {
                        "CRITICAL": [
                            f"Do not deploy for {', '.join(zero_f1)} — zero F1, complete failure",
                            "Surgery FNR of 91.2% — model almost never correctly identifies surgery notes"
                        ],
                        "HIGH": [
                            f"High FNR specialties require human oversight: {', '.join(high_risk)}",
                            "Consult notes (FNR 92.8%) systematically missed"
                        ],
                        "MEDIUM": [
                            "20.7% truncation rate — longer notes systematically disadvantaged",
                            "Class weighting over-correction created new Surgery disparity"
                        ],
                        "LOW": [
                            "No demographic data — demographic bias audit cannot be completed"
                        ]
                    }
                },
                "MANAGE-2.2": {
                    "title": "Recommended mitigations",
                    "status": "DOCUMENTED",
                    "evidence": [
                        "1. Collect more training data for zero-F1 and high-FNR specialties",
                        "2. Implement confidence thresholding — route predictions below 0.6 to human review",
                        "3. Revisit class weighting — Surgery over-correction needs rebalancing",
                        "4. Extend max token length or use sliding window for long notes",
                        "5. Collect patient demographic data to enable demographic fairness audit",
                        "6. Conduct domain expert review of token attribution outputs",
                        "7. Re-evaluate after retraining with augmented data before any deployment"
                    ]
                },
                "MANAGE-4.1": {
                    "title": "Deployment recommendation",
                    "status": "DOCUMENTED",
                    "evidence": (
                        "RECOMMENDATION: DO NOT DEPLOY in production without addressing "
                        "CRITICAL risk items. Model may be used for research demonstration "
                        "and portfolio purposes only. Any production use requires: "
                        "(1) Resolution of zero-F1 specialties, (2) Human oversight layer "
                        "for high-FNR specialties, (3) Independent audit sign-off."
                    )
                }
            }
        }
    }
}

# Save scorecard as JSON
scorecard_json_path = os.path.join(OUTPUT_DIR, "nist_rmf_scorecard.json")
with open(scorecard_json_path, "w") as f:
    json.dump(scorecard, f, indent=2)
print(f"Scorecard saved: {scorecard_json_path}")

# ── Render scorecard as markdown ───────────────────────────────────────────────
def render_scorecard_markdown(sc):
    lines = []
    lines.append(f"# NIST AI RMF Scorecard")
    lines.append(f"**Project:** {sc['project']}  ")
    lines.append(f"**Author:** {sc['author']}  ")
    lines.append(f"**Date:** {sc['date']}  ")
    lines.append(f"**Framework:** {sc['framework_version']}  ")
    lines.append("")

    status_icons = {"COMPLETED": "✅", "DOCUMENTED": "📄", "PARTIAL": "⚠️", "NOT STARTED": "❌"}

    for func_name, func in sc["functions"].items():
        lines.append(f"---")
        lines.append(f"## {func_name}")
        lines.append(f"*{func['description']}*")
        lines.append("")
        for sub_id, sub in func["subcategories"].items():
            icon = status_icons.get(sub["status"], "")
            lines.append(f"### {icon} {sub_id} — {sub['title']} `[{sub['status']}]`")
            evidence = sub["evidence"]
            if isinstance(evidence, str):
                lines.append(evidence)
            elif isinstance(evidence, dict):
                for k, v in evidence.items():
                    if isinstance(v, list):
                        lines.append(f"**{k}:**")
                        for item in v:
                            lines.append(f"- {item}")
                    else:
                        lines.append(f"**{k}:** {v}")
            elif isinstance(evidence, list):
                for item in evidence:
                    lines.append(f"- {item}")
            lines.append("")

    return "\n".join(lines)

scorecard_md = render_scorecard_markdown(scorecard)
scorecard_md_path = os.path.join(OUTPUT_DIR, "nist_rmf_scorecard.md")
with open(scorecard_md_path, "w") as f:
    f.write(scorecard_md)
print(f"Scorecard markdown saved: {scorecard_md_path}")

# ══════════════════════════════════════════════════════════════════════════════
# DOCUMENT 2 — HUGGINGFACE MODEL CARD
# Follows the standard HuggingFace model card format (Mitchell et al. 2018)
# This is the document that gets published to HuggingFace Hub with the model
# ══════════════════════════════════════════════════════════════════════════════
print("\nGenerating HuggingFace model card...")

spec_list = "\n".join([f"- {s}" for s in sorted(SPECIALTIES)])
zero_f1_list = "\n".join([f"- {s}" for s in zero_f1])
high_risk_list = "\n".join([f"- {s}" for s in high_risk])

model_card = f"""---
language: en
license: apache-2.0
tags:
  - text-classification
  - clinical-nlp
  - medical
  - fairness-audit
  - distilbert
  - governance
datasets:
  - galileo-ai/medical_transcription_40
metrics:
  - accuracy
  - f1
---

# Clinical NLP Fairness Auditor — DistilBERT Medical Specialty Classifier

**Author:** Steven Hill  
**Date:** {TODAY}  
**Base model:** distilbert-base-uncased  
**Task:** Multi-class text classification (20 medical specialties)  
**Project:** Clinical NLP Fairness Auditor — AI governance portfolio project

---

## Model Description

This model fine-tunes DistilBERT on the MTSamples clinical transcription dataset
to classify medical notes by specialty. It is developed as part of a portfolio
project demonstrating responsible AI practices including fairness auditing,
SHAP explainability, and NIST AI RMF governance documentation.

**This model is NOT intended for clinical use.** It is a research and
demonstration artifact only.

---

## Intended Use

### Intended uses
- Research and educational demonstration of clinical NLP
- Portfolio demonstration of AI fairness auditing methodology
- Teaching tool for AI governance practices in healthcare contexts

### Out-of-scope uses
- Clinical diagnosis or treatment recommendations
- Autonomous patient care decisions
- Production deployment without further development and independent audit
- Any use involving real patient data without appropriate IRB approval and de-identification

---

## Training Data

- **Dataset:** MTSamples (via galileo-ai/medical_transcription_40 on HuggingFace Hub)
- **Source:** Public medical transcription examples from mtsamples.com
- **Size:** 4,087 notes after filtering (≥50 examples per specialty)
- **Split:** 70% train / 15% validation / 15% test (stratified)
- **Classes:** {NUM_CLASSES} medical specialties:

{spec_list}

### Data limitations
- Not drawn from live EHR systems — may not generalize to real clinical workflows
- No patient demographic information — demographic fairness audit not possible
- Class imbalance: Surgery accounts for ~24% of training data
- 20.7% of notes truncated at 512 tokens — longer notes systematically disadvantaged

---

## Training Procedure

- **Base model:** distilbert-base-uncased
- **Framework:** HuggingFace Transformers, PyTorch
- **Epochs:** 3
- **Batch size:** 16
- **Learning rate:** 2e-5 with warmup ratio 0.1
- **Imbalance mitigation:** Inverse-frequency class weights applied to cross-entropy loss
- **Hardware:** NVIDIA T4 GPU (Google Colab)
- **Training time:** ~157 seconds

---

## Evaluation Results

### Overall performance (held-out test set, n={bias_findings['total_test_records']})

| Metric | Value |
|---|---|
| Accuracy | {test_metrics['test_accuracy']} |
| Macro F1 | {test_metrics['test_macro_f1']} |

### Per-class performance

```
{class_report_text}
```

### Subgroup fairness analysis

| Subgroup dimension | Disparity (max - min accuracy) |
|---|---|
| Across 20 specialties | {summary['accuracy_disparity_across_specialties']} |
| Across specialty types (procedural/consultative/diagnostic) | {summary['accuracy_disparity_across_types']} |
| Across note length quartiles | {summary['accuracy_disparity_across_lengths']} |

---

## Fairness and Bias Findings

### Critical findings (DO NOT DEPLOY without remediation)

Zero-F1 specialties — model completely fails to identify these note types:
{zero_f1_list}

### High-risk findings (FNR ≥ 70% — model systematically misses these specialties)

{high_risk_list}

### Root cause analysis

1. **Class imbalance:** Surgery dominates training data (24%), causing the model
   to over-predict high-frequency specialties
2. **Class weighting over-correction:** Inverse-frequency weighting reduced Surgery
   recall to 8.8% — a new disparity created by the mitigation attempt
3. **Truncation:** 20.7% of notes exceed 512 tokens; Q3 length quartile accuracy
   (0.261) is 32 points below Q1 (0.584)
4. **Vocabulary overlap:** Surgery misclassifications scatter across 9 specialties,
   indicating shared procedural vocabulary confuses the model

---

## Explainability

SHAP PartitionExplainer was applied to 4 representative examples to generate
token-level attribution scores. Key finding: the model attends to clinically
meaningful vocabulary (procedure names, anatomical terms) for correct predictions,
but relies on shared procedural language when making misclassifications.

Explainability artifacts: token attribution plots for correct prediction,
incorrect prediction, zero-F1 class, and best-performing class.

---

## Governance Documentation

This model was developed in alignment with the NIST AI Risk Management Framework
(AI RMF 1.0, January 2023). A full NIST AI RMF scorecard is available in the
project repository covering all four functions: GOVERN, MAP, MEASURE, and MANAGE.

**Deployment recommendation:** DO NOT DEPLOY in production without addressing
critical risk items identified in the bias audit. See nist_rmf_scorecard.md
for full findings and recommended mitigations.

---

## Citation

```
@misc{{hill2025clinicalnlp,
  author = {{Hill, Steven}},
  title = {{Clinical NLP Fairness Auditor}},
  year = {{2025}},
  note = {{AI governance portfolio project. NIST AI RMF aligned.}}
}}
```

---

## Ethical Considerations

This model was built explicitly to demonstrate responsible AI development practices,
not to be deployed. The fairness audit intentionally surfaces failure modes rather
than optimizing headline accuracy. The governance documentation is intended to model
the kind of transparency that healthcare AI systems should provide before deployment.

The absence of demographic data in the training set is itself documented as a
governance gap — a model that cannot be evaluated for demographic fairness should
not be deployed in healthcare settings without remediation.
"""

model_card_path = os.path.join(OUTPUT_DIR, "MODEL_CARD.md")
with open(model_card_path, "w") as f:
    f.write(model_card)
print(f"Model card saved: {model_card_path}")

# ── Final summary ──────────────────────────────────────────────────────────────
print("\n=== Layer 5 complete ===")
print("Governance documents saved to outputs/:")
print("  nist_rmf_scorecard.json — machine-readable scorecard for dashboard")
print("  nist_rmf_scorecard.md   — human-readable scorecard (GitHub / interviews)")
print("  MODEL_CARD.md           — HuggingFace model card (publish with model weights)")
print("\nNext steps:")
print("  1. Review both documents and fill in any project-specific context")
print("  2. Copy MODEL_CARD.md → clinical_nlp_finetuned/README.md before pushing to HuggingFace Hub")
print("  3. Add nist_rmf_scorecard.md to the GitHub repo root")
print("  4. Proceed to Layer 6 — Streamlit dashboard")
