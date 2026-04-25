# NIST AI RMF Scorecard
**Project:** Clinical NLP Fairness Auditor  
**Author:** Steven Hill  
**Date:** 2026-04-24  
**Framework:** NIST AI RMF 1.0 (January 2023)  

---
## GOVERN
*Establishes organizational context, policies, roles, and accountability structures for responsible AI development.*

### ⚠️ GOVERN-1.1 — Policies and accountability `[PARTIAL]`
Project developed by a single researcher (Steven Hill) as a portfolio and educational artifact. No formal organizational AI policy exists in this context. In a production setting, governance policy would need to define ownership, escalation paths, and approval gates before deployment.

### ⚠️ GOVERN-1.2 — Roles and responsibilities `[PARTIAL]`
Researcher performed all roles: data engineer, ML engineer, fairness auditor, and governance documentarian. A production deployment would require separation of these roles and independent audit sign-off.

### 📄 GOVERN-4.1 — Organizational risk tolerance `[DOCUMENTED]`
Risk tolerance explicitly set to NOT DEPLOY for specialties with zero F1: Pediatrics - Neonatal, Hematology - Oncology. High-FNR specialties (Pediatrics - Neonatal, Hematology - Oncology, Consult - History and Phy., Surgery, General Medicine) flagged as requiring human oversight before any production use.

---
## MAP
*Identifies the AI system's context, intended use, stakeholders, and potential harms before development and deployment.*

### 📄 MAP-1.1 — Intended use `[DOCUMENTED]`
System is designed to classify clinical transcription notes by medical specialty. Intended use: administrative routing and triage support in healthcare settings. NOT intended for: clinical diagnosis, treatment decisions, or autonomous patient care.

### 📄 MAP-1.5 — Stakeholders and affected populations `[DOCUMENTED]`
Primary stakeholders: healthcare administrators, clinical informatics teams. Affected populations: patients whose records are classified, clinicians whose notes are processed. Vulnerable populations: pediatric and oncology patients, whose specialties show zero-F1 classification failure.

### 📄 MAP-2.1 — Potential harms `[DOCUMENTED]`
Identified harms: (1) Misrouted clinical notes causing delayed specialist referral. (2) Zero-F1 failure in Hematology-Oncology and Pediatrics could cause complete miss of notes requiring urgent specialist attention. (3) 20.7% truncation rate systematically disadvantages long-note specialties. (4) Absence of demographic data prevents evaluation of disparate impact on protected groups.

### 📄 MAP-3.5 — Data provenance and limitations `[DOCUMENTED]`
Training data: MTSamples public transcription dataset (4,087 notes after filtering, 20 specialties). Source: mtsamples.com via HuggingFace Hub (galileo-ai/medical_transcription_40). Limitations: (1) Not drawn from live EHR systems — may not generalize to real clinical workflows. (2) No patient demographics. (3) Class imbalance: Surgery = 24% of dataset. (4) 20.7% of notes truncated at 512 tokens.

---
## MEASURE
*Analyzes and assesses AI risks using quantitative and qualitative methods, including bias, fairness, explainability, and performance.*

### ✅ MEASURE-1.1 — Overall performance `[COMPLETED]`
**test_accuracy:** 0.4186
**test_macro_f1:** 0.4407
**test_set_size:** 614
**evaluation_method:** Held-out test set (15% stratified split)

### ✅ MEASURE-2.2 — Explainability `[COMPLETED]`
SHAP PartitionExplainer applied to 4 representative examples: correct prediction, incorrect prediction, zero-F1 class, and best-performing class. Token-level attribution plots generated and saved. Key finding: Surgery misclassifications show model attending to procedural vocabulary shared across specialties.

### ✅ MEASURE-2.5 — Bias and fairness — subgroup analysis `[COMPLETED]`
**specialty_accuracy_disparity:** 0.9333
**specialty_type_disparity:** 0.3405
**note_length_disparity:** 0.323
**zero_f1_specialties:**
- Pediatrics - Neonatal
- Hematology - Oncology
**high_fnr_specialties:**
- Pediatrics - Neonatal
- Hematology - Oncology
- Consult - History and Phy.
- Surgery
- General Medicine
**demographic_fairness:** NOT POSSIBLE — no demographic data in dataset

### ✅ MEASURE-2.6 — Robustness — distribution analysis `[COMPLETED]`
Note length quartile analysis confirms accuracy degrades for medium-length notes (Q3: 0.261 vs Q1: 0.584). Truncation at 512 tokens identified as a systematic robustness failure for longer clinical notes.

---
## MANAGE
*Treats, responds to, and monitors AI risks based on MEASURE findings. Prioritizes mitigations and establishes deployment gates.*

### ✅ MANAGE-1.1 — Risk prioritization `[COMPLETED]`
**CRITICAL:**
- Do not deploy for Pediatrics - Neonatal, Hematology - Oncology — zero F1, complete failure
- Surgery FNR of 91.2% — model almost never correctly identifies surgery notes
**HIGH:**
- High FNR specialties require human oversight: Pediatrics - Neonatal, Hematology - Oncology, Consult - History and Phy., Surgery, General Medicine
- Consult notes (FNR 92.8%) systematically missed
**MEDIUM:**
- 20.7% truncation rate — longer notes systematically disadvantaged
- Class weighting over-correction created new Surgery disparity
**LOW:**
- No demographic data — demographic bias audit cannot be completed

### 📄 MANAGE-2.2 — Recommended mitigations `[DOCUMENTED]`
- 1. Collect more training data for zero-F1 and high-FNR specialties
- 2. Implement confidence thresholding — route predictions below 0.6 to human review
- 3. Revisit class weighting — Surgery over-correction needs rebalancing
- 4. Extend max token length or use sliding window for long notes
- 5. Collect patient demographic data to enable demographic fairness audit
- 6. Conduct domain expert review of token attribution outputs
- 7. Re-evaluate after retraining with augmented data before any deployment

### 📄 MANAGE-4.1 — Deployment recommendation `[DOCUMENTED]`
RECOMMENDATION: DO NOT DEPLOY in production without addressing CRITICAL risk items. Model may be used for research demonstration and portfolio purposes only. Any production use requires: (1) Resolution of zero-F1 specialties, (2) Human oversight layer for high-FNR specialties, (3) Independent audit sign-off.
