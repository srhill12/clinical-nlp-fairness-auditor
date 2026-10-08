# NIST AI RMF Scorecard

**Project:** Clinical NLP Fairness Auditor  
**Author:** Steven Hill  
**Audit date:** 2026-04-24  
**Revised:** 2026-10-07  
**Framework:** NIST AI RMF 1.0 (NIST AI 100-1, January 2023)

This scorecard maps the work done in this project to NIST AI RMF subcategories. It records what this project did, not what an organization would need to do. It is not a statement of conformance. The author trained the model and conducted the audit, so this is a self-audit, not an independent one.

**Status key:** `COMPLETED` done, with evidence in this repository; `DOCUMENTED` decision or analysis recorded; `PARTIAL` done in part, with the gap stated; `NOT MET` not done, stated as a limitation.

## Revision log

- 2026-10-07: Corrected subcategory IDs. The 2026-04-24 version mislabeled most entries (for example, explainability under MEASURE 2.2, which covers human-subject evaluations; fairness under MEASURE 2.5, which covers validity and reliability).
- 2026-10-07: Replaced the 20.7% truncation figure, which could not be reproduced and is contradicted by the committed test data, with 66.6% (409 of 614 test notes) computed by scripts/build_test_index.py.
- 2026-10-07: Corrected the root-cause statement. The model under-predicts the largest classes and over-predicts most small ones; the earlier text said it over-predicted high-frequency classes.
- 2026-10-07: Reconciled the demographic-data gap with the model card. The earlier scorecard rated it LOW while the model card said deployment should not proceed without it. It is now a deployment precondition.
- 2026-10-07: Narrowed the use statement in MAP 1.1. The 2026-04-24 version said 'administrative routing and triage support'. 'Triage' was used loosely to mean routing, but the word has a specific meaning under EU AI Act Annex III point 5(d). The use is now stated as administrative routing only, with triage and patient prioritization out of scope.
- The 2026-04-24 version remains in git history.

## GOVERN

### GOVERN 2.1: Roles, responsibilities, and lines of communication are documented `[PARTIAL]`

One person trained the model and conducted the audit. There was no separation between developer and assessor, so this is a self-audit. Any deployment decision would require an independent assessor (see MEASURE 1.3).

### GOVERN 4.2: Risks and potential impacts are documented and communicated `[COMPLETED]`

Risks and impacts are recorded in this scorecard, the model card, and outputs/bias_audit_findings.json, and the model card is published with the model weights on HuggingFace Hub.

### GOVERN 6.1: Third-party risks, including intellectual property, are addressed `[PARTIAL]`

Training data comes from a third-party dataset (galileo-ai/medical_transcription_40) that has no dataset card or license. The repository no longer redistributes note text. Rights to train on and publish a model derived from the data have not been confirmed; this is an open item (see MAP 4.1).

## MAP

### MAP 1.1: Intended purpose, context, and potential impacts are documented `[DOCUMENTED]`

The model is a research artifact. The hypothetical use evaluated is administrative routing of transcribed notes to specialty work queues. Out of scope: diagnosis, treatment decisions, emergency triage, and patient prioritization. Affected parties in that use would be patients whose notes are misrouted and clinicians who receive the queues.

### MAP 2.1: The task and the method used to implement it are defined `[DOCUMENTED]`

20-class, single-label text classification. distilbert-base-uncased fine-tuned with cross-entropy loss using inverse-frequency class weights. Inputs are truncated at 512 tokens.

### MAP 2.3: Data selection, representativeness, and construct validity are documented `[DOCUMENTED]`

**Source:** MTSamples transcription samples, via galileo-ai/medical_transcription_40 on HuggingFace Hub  
**Size:** 4,087 notes after keeping specialties with at least 50 examples (recorded at training time); 614-note held-out test set  
**Limitations:**
- Sample transcriptions, not notes drawn from a live EHR; generalization to real workflows is untested
- No patient demographic attributes
- Class imbalance: Surgery is about 24% of the data
- Labels overlap: MTSamples lists some notes under more than one specialty. In the test set, 8 notes appear twice with different labels (16 rows)
- 66.6% of test notes (409 of 614) exceed 512 tokens and are truncated

### MAP 4.1: Legal and technology risks of components, including third-party data, are mapped `[PARTIAL]`

The dataset has no published license or card. Note text was removed from the repository and its history; the audit now ships a text-free index with source IDs and a script to rebuild text locally. Attribution to MTSamples and the HuggingFace dataset is in the README. Training rights remain unconfirmed.

### MAP 5.1: Likelihood and magnitude of each identified impact are documented `[DOCUMENTED]`

With 41.9% overall accuracy, misrouting is likely for most note types. Magnitude is highest where recall is zero: every Pediatrics-Neonatal and Hematology-Oncology note in the test set was misrouted, which in the hypothetical use would delay specialist review for pediatric and oncology patients.

## MEASURE

### MEASURE 1.1: Metrics are selected; risks that cannot be measured are documented `[COMPLETED]`

Metrics: accuracy, macro F1, per-class recall, false negative rate (1 minus recall), and max-minus-min accuracy gaps across subgroups. Protected-class fairness could not be measured because the dataset has no demographic attributes. This is documented as a gap and treated as a deployment precondition (MANAGE 1.1).

### MEASURE 1.3: Independent assessors are involved `[NOT MET]`

Self-audit. No independent assessor or clinical domain expert reviewed the work.

### MEASURE 2.1: Test sets, metrics, and tools are documented `[COMPLETED]`

Held-out stratified test set of 614 notes (15%). Per-note results in data/test_predictions.csv. Analysis in src/layer4_bias_audit.py; truncation counts from scripts/build_test_index.py.

### MEASURE 2.3: Performance is measured and documented `[PARTIAL]`

Test accuracy 41.9%, macro F1 44.1% (test_metrics.json, classification_report.txt). Performance has not been demonstrated under conditions similar to a deployment setting.

### MEASURE 2.5: Validity and reliability; limits of generalizability documented `[DOCUMENTED]`

The system is not demonstrated to be valid and reliable. Accuracy varies with note length: 58.4% (Q1) vs 26.1% (Q3), a 32.3-point gap. Truncated notes score 35.9% vs 53.7% for untruncated notes, but truncation alone does not explain the length gap: Q3 and Q4 are both fully truncated, yet Q4 scores 40.9%. Label overlap and the non-EHR source further limit generalization.

### MEASURE 2.9: The model is explained and output is interpreted in context `[PARTIAL]`

SHAP PartitionExplainer applied to 4 hand-picked examples, using the first 300 words of each note. In the misclassified Surgery example (a cardiac catheterization note predicted as Cardiovascular / Pulmonary), the top attributions are cardiac terms such as 'coronary' and 'catheterization'. This is illustrative, not a systematic explanation of model behavior.

### MEASURE 2.11: Fairness and bias are evaluated and results documented `[PARTIAL]`

**Evaluated:** Subgroup performance disparities across specialty, specialty type, and note length  
**Specialty gap:** 93.3 points (Discharge Summary 93.3% vs Hematology-Oncology 0.0%)  
**Specialty type gap:** 34.1 points (Diagnostic / Administrative 64.0% vs Consultative 29.9%)  
**Length gap:** 32.3 points (Q1 58.4% vs Q3 26.1%)  
**Zero recall:**
- Pediatrics - Neonatal
- Hematology - Oncology
**Fnr 70pct or higher:**
- Pediatrics - Neonatal
- Hematology - Oncology
- Consult - History and Phy.
- Surgery
- General Medicine
**Not evaluated:** Protected-class fairness (no demographic attributes in the data)  

## MANAGE

### MANAGE 1.1: A determination is made whether deployment should proceed `[DOCUMENTED]`

**Decision:** DO NOT DEPLOY  
**Preconditions before any deployment:**
- Zero-recall specialties resolved
- Human review in place for high-FNR specialties
- Protected-class performance evaluated on data that includes demographic attributes
- Independent audit sign-off

### MANAGE 1.2: Treatment of risks is prioritized `[DOCUMENTED]`

**CRITICAL:**
- Zero recall for Pediatrics - Neonatal and Hematology - Oncology
- Surgery recall of 8.8% (FNR 91.2%)
**HIGH:**
- Consult - History and Phy. FNR of 92.8%
- No demographic attributes: protected-class fairness cannot be evaluated (deployment precondition)
- 66.6% of notes truncated at 512 tokens
**MEDIUM:**
- Class-weight over-correction pattern (largest classes under-predicted; Emergency Room Reports predicted 74 times for 10 true notes)
- Label overlap in source data

### MANAGE 1.3: Responses to high-priority risks are developed and documented `[DOCUMENTED]`

- Add training data for zero-recall and high-FNR specialties
- Compare inverse-frequency weights against an unweighted baseline and tempered weights before choosing a scheme
- Route low-confidence predictions to human review, with a threshold calibrated on validation data
- Test a sliding window or a longer-context model for long notes and check whether it closes the length gap
- Deduplicate cross-listed notes or reframe the task as multi-label; check for train/test duplicates
- Obtain data with demographic attributes and evaluate protected-class performance
- Have a clinical domain expert review errors and SHAP outputs
- Commission an independent audit
- Confirm rights to the training data

### MANAGE 1.4: Residual risks are documented `[DOCUMENTED]`

Even with the responses above, residual risks include: performance on real EHR notes is unknown, label ambiguity limits achievable accuracy, and the audit methodology itself has not been independently reviewed.
