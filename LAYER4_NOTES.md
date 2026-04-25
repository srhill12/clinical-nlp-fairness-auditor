## Layer 4 summary — Governance documentation note

| Finding | Value | Implication |
|---|---|---|
| Overall accuracy | 0.4186 | Baseline for all subgroup comparisons |
| Specialty accuracy disparity | 0.9333 | Discharge Summary (0.93) vs Hematology-Oncology (0.00) |
| Specialty type disparity | 0.3405 | Consultative (0.30) vs Diagnostic/Admin (0.64) |
| Note length disparity | 0.323 | Q1 shortest (0.58) vs Q3 medium-long (0.26) |
| Zero-F1 specialties | Pediatrics-Neonatal, Hematology-Oncology | Complete classification failure — do not deploy |
| High-risk FNR specialties | Pediatrics, Hematology, Consult, Surgery, General Medicine | FNR ≥ 70% — systematic miss rate |
| Dominant misclassification | Surgery → Orthopedic (30 cases) | Procedural vocabulary overlap |
| NIST AI RMF mapping | MEASURE 2.5, 2.6 / MANAGE 2.2 | Bias, robustness, and mitigation documented |

### Recommended mitigations
1. Do not deploy on Hematology-Oncodiatrics-Neonatal without retraining
2. Increase training data for zero-F1 and high-FNR specialties
3. Implement confidence thresholding — route low-confidence predictions to human review
4. Revisit class weighting strategy for Surgery — current weights over-corrected
5. Collect patient demographic data to enable demographic fairness audit
