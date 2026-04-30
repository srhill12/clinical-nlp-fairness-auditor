# Clinical NLP Fairness Auditor

A responsible AI portfolio project demonstrating end-to-end development of a clinical NLP system with embedded fairness auditing, SHAP explainability, and NIST AI RMF governance documentation.

**This project does not just build a model — it audits one.**

---

## What this project does

A fine-tuned DistilBERT model classifies clinical transcription notes by medical specialty (20 classes). The model is then subjected to a structured fairness audit that surfaces disparity findings, explains predictions with SHAP token attributions, and produces governance documentation aligned to the NIST AI Risk Management Framework.

The result is a five-tab Streamlit dashboard that lets anyone — technical or not — explore the model's predictions, understand its failure modes, and read the governance documentation that would accompany a responsible deployment review.

---

## Model on HuggingFace Hub

The fine-tuned model weights and model card are hosted on HuggingFace Hub:  
🤗 [srhill12/clinical-nlp-fairness-auditor](https://huggingface.co/srhill12/clinical-nlp-fairness-auditor)

---

## Live demo

## Architecture

```
Layer 1 — Data ingestion & preprocessing
          MTSamples clinical notes → cleaned, tokenized, split
          Tool: Google Colab + HuggingFace Datasets

Layer 2 — DistilBERT fine-tuning
          20-class specialty classification with weighted loss
          Tool: HuggingFace Trainer, T4 GPU

Layer 3 — SHAP explainability
          Token-level attribution for 4 governance scenarios
          Tool: SHAP PartitionExplainer

Layer 4 — Fairness bias audit
          Subgroup analysis: specialty, type, note length, FNR
          Tool: Custom Python (pandas, matplotlib)

Layer 5 — NIST AI RMF governance
          Scorecard + HuggingFace model card generation
          Tool: Custom Python

Layer 6 — Streamlit dashboard
          Five-tab interactive audit app
          Tool: Streamlit
```

---

## Key findings

This project is designed to surface failure modes, not hide them. The audit found:

| Finding | Detail |
|---|---|
| Overall test accuracy | 41.9% |
| Overall macro F1 | 44.1% |
| Accuracy disparity | 0.933 — Discharge Summary (93.3%) vs. Hematology-Oncology (0.0%) |
| Zero-F1 specialties | Hematology-Oncology, Pediatrics-Neonatal — complete classification failure |
| Surgery FNR | 91.2% — class weighting over-correction created a new disparity |
| Note length disparity | Q3 notes (414–625 words) accuracy = 26.1% vs. Q1 = 58.4% |
| Demographic fairness | Cannot be evaluated — no demographic data in training set (documented gap) |

**Deployment recommendation:** DO NOT DEPLOY without retraining on zero-F1 specialties, implementing confidence thresholding, and completing an independent audit.

---

## Governance documentation

| Document | Description |
|---|---|
| [`nist_rmf_scorecard.md`](nist_rmf_scorecard.md) | Full NIST AI RMF alignment across GOVERN, MAP, MEASURE, MANAGE |
| [`outputs/MODEL_CARD.md`](outputs/MODEL_CARD.md) | HuggingFace model card with intended use, limitations, and ethical considerations |
| [`outputs/bias_audit_findings.json`](outputs/bias_audit_findings.json) | Machine-readable structured bias findings |

---

## Dashboard tabs

| Tab | Contents |
|---|---|
| 🔬 Live Prediction | Paste any clinical note — get a specialty prediction with confidence scores |
| 🔍 SHAP Explanations | Token attribution plots for 4 scenarios: correct, incorrect, zero-F1, best performer |
| ⚖️ Bias Audit | Four subgroup analyses with disparity metrics and governance flags |
| 📋 NIST RMF Scorecard | Interactive GOVERN / MAP / MEASURE / MANAGE scorecard |
| 📄 Model Card | Full HuggingFace model card with download |

---

## Tech stack

| Component | Technology |
|---|---|
| Base model | distilbert-base-uncased (HuggingFace) |
| Fine-tuning | HuggingFace Transformers, PyTorch |
| Explainability | SHAP PartitionExplainer |
| Dashboard | Streamlit |
| Governance framework | NIST AI RMF 1.0 |
| Training compute | Google Colab T4 GPU |
| Dataset | MTSamples via galileo-ai/medical_transcription_40 |

---

## Project structure

```
clinical-nlp-fairness-auditor/
├── src/
│   ├── layer3_shap.py           # SHAP explainability
│   ├── layer4_bias_audit.py     # Fairness bias audit
│   ├── layer5_governance.py     # NIST RMF scorecard + model card
│   └── layer6_dashboard.py      # Streamlit dashboard
├── notebooks/
│   ├── layer1_data_ingestion.ipynb   # Colab: data preprocessing
│   └── layer2_finetuning.ipynb       # Colab: DistilBERT fine-tuning
├── outputs/
│   ├── bias_audit_findings.json
│   ├── bias_audit_specialty_accuracy.png
│   ├── bias_audit_specialty_type.png
│   ├── bias_audit_note_length.png
│   ├── bias_audit_fnr.png
│   ├── shap_data.json
│   ├── shap_plot_*.png
│   ├── nist_rmf_scorecard.json
│   ├── nist_rmf_scorecard.md
│   └── MODEL_CARD.md
├── clinical_nlp_finetuned/      # Fine-tuned model weights
├── label_map.json
├── test_predictions.csv
├── test_metrics.json
├── classification_report.txt
├── nist_rmf_scorecard.md
├── requirements.txt
└── README.md
```

---

## Regulatory relevance

This project demonstrates applied knowledge of:

- **NIST AI RMF 1.0** — all four functions (GOVERN, MAP, MEASURE, MANAGE)
- **EU AI Act** — Article 13 transparency requirements, high-risk AI system classification
- **Texas TRAIGA** — AI governance requirements relevant to Texas-based organizations
- **Disparate impact** — FNR parity analysis maps to EEOC/HHS standards for algorithmic fairness
- **HuggingFace model card standard** — Mitchell et al. (2018), now widely adopted as a disclosure norm

---

## About

Built by **Steven Hill**, MSAI candidate at Purdue University (Management & Policy track).  
Focus: AI governance, responsible AI, and the intersection of policy and technical practice.
- GitHub: [github.com/srhill12](https://github.com/srhill12)
- HuggingFace: [huggingface.co/srhill12](https://huggingface.co/srhill12)
- Related projects: [AI Bias Audit Tool](https://github.com/srhill12/ai-bias-audit-tool) · [US Federal AI Policy Tracker](https://github.com/srhill12/ai-policy-tracker)
