# Clinical NLP Fairness Auditor

An audit of a clinical text classifier for performance disparities, ending in a documented do-not-deploy recommendation.

The author trained a DistilBERT model to sort clinical transcription notes into 20 medical specialties, then audited it. The headline finding is that the mitigation applied for class imbalance appears to have created a new disparity. Inverse-frequency class weights were used in training to protect small specialties. In the result, Surgery, the largest class, is recognized only 8.8% of the time, while Emergency Room Reports, with 10 test notes, is predicted 74 times. The audit also found two specialties with zero recall, a 32-point accuracy gap across note lengths, and no demographic data with which to evaluate protected-class fairness.

The model card is on HuggingFace Hub: [srhill12/clinical-nlp-fairness-auditor](https://huggingface.co/srhill12/clinical-nlp-fairness-auditor).

---

## Key findings

Every figure below can be traced to a file in this repository.

| Finding | Result | Source |
|---|---|---|
| Overall test accuracy | 41.9% (614 held-out notes) | [`test_metrics.json`](test_metrics.json) |
| Macro F1 | 44.1% | [`test_metrics.json`](test_metrics.json) |
| Accuracy gap across specialties | 93.3 percentage points: Discharge Summary 93.3% vs Hematology-Oncology 0.0%. This is a difference, not a ratio. | [`bias_audit_findings.json`](outputs/bias_audit_findings.json), `per_specialty` |
| Zero-recall specialties | Pediatrics-Neonatal (0 of 9 notes) and Hematology-Oncology (0 of 12) | [`classification_report.txt`](classification_report.txt) |
| Surgery recall | 8.8% (13 of 148). The 91.2% false negative rate reported elsewhere is the same measurement (1 minus recall). | [`classification_report.txt`](classification_report.txt); `false_negative_rate` in findings |
| Prediction volume | Surgery predicted 21 times for 148 true notes; Emergency Room Reports predicted 74 times for 10 | `prediction_volume` in findings |
| Accuracy gap across note-length quartiles | 32.3 points, the largest gap between any two quartiles: Q1 58.4%, Q2 41.8%, Q3 26.1%, Q4 40.9% | `note_length_quartile` in findings |
| 512-token truncation | 66.6% of test notes (409 of 614) exceed the limit. Accuracy is 35.9% on truncated notes vs 53.7% on the rest. | `truncation` in findings; [`scripts/build_test_index.py`](scripts/build_test_index.py) |
| Label overlap in source data | 8 test notes appear twice with different specialty labels | `label_overlap` in findings |
| Protected-class fairness | Not evaluable: the dataset has no demographic attributes | [Scorecard](outputs/nist_rmf_scorecard.md), MEASURE 1.1 |

**What the evidence does and does not show**

- **Class weighting.** The prediction pattern (the two largest classes heavily under-predicted, most small classes over-predicted) is consistent with the class weights over-correcting. An unweighted baseline was not retained, so the attribution rests on that pattern, not on a controlled comparison.
- **Truncation.** Truncated notes score lower, but truncation does not explain the length gap by itself. Q3 and Q4 are both fully truncated, yet Q4 outperforms Q3 by 14.8 points. Specialty mix by note length is a likely confounder.
- **Label overlap.** MTSamples lists some notes under more than one specialty, so some errors may be valid alternative labels rather than model mistakes.

## Deployment recommendation

**Do not deploy.** Before any deployment decision, all four of these are required (scorecard, MANAGE 1.1):

1. Zero-recall specialties resolved
2. Human review in place for specialties with a false negative rate of 70% or higher
3. Protected-class performance evaluated on data that includes demographic attributes
4. Independent audit sign-off

## Explainability

SHAP (PartitionExplainer) was applied to four hand-picked test notes, using the first 300 words of each. In the misclassified Surgery example, a cardiac catheterization note predicted as Cardiovascular / Pulmonary, the strongest attributions are cardiac terms such as "coronary" and "catheterization." In the Hematology-Oncology example, a lung cancer consult also predicted as Cardiovascular / Pulmonary, "pulmonary" is among the strongest attributions. In both cases the model keys on organ-system vocabulary that crosses specialty boundaries. With four examples this is illustrative, not a systematic explanation. Plots and values are in [`outputs/`](outputs/).

## Corrections

This audit was first published on 2026-04-24 and corrected on 2026-10-07:

- The original documents reported that 20.7% of notes were truncated at 512 tokens. That figure could not be reproduced, and the committed test data contradicts it: at least 35% of test notes exceed 512 words, and every such note exceeds 512 tokens. The recomputed figure is 66.6%.
- The original documents attributed the note-length gap to truncation. The quartile data does not support that on its own.
- The original root-cause analysis said the model over-predicts high-frequency specialties. It does the opposite.
- The original scorecard used incorrect NIST AI RMF subcategory IDs for most entries and rated the demographic-data gap as low priority, which conflicted with the model card. Both are corrected; the [scorecard revision log](outputs/nist_rmf_scorecard.md#revision-log) lists every change.

## Limitations

- **Self-audit.** The author trained the model and conducted the audit. An independent audit is a deployment precondition.
- **No unweighted baseline.** See the class weighting note above.
- **Training code not included.** Data preparation and fine-tuning ran in Google Colab; those notebooks are not in this repository. Training settings are recorded in the model card.
- **Limited explainability.** SHAP covers four examples, truncated to 300 words.
- **Source data.** MTSamples contains sample transcriptions, not notes from a live EHR, and has no demographic attributes. The specialty-type grouping used in one analysis is the author's judgment.

## Governance documentation

| Document | Contents |
|---|---|
| [`outputs/nist_rmf_scorecard.md`](outputs/nist_rmf_scorecard.md) | Mapping of the project's work to NIST AI RMF 1.0 subcategories, with a status for each |
| [`outputs/MODEL_CARD.md`](outputs/MODEL_CARD.md) | Model card, published unchanged on HuggingFace Hub |
| [`outputs/bias_audit_findings.json`](outputs/bias_audit_findings.json) | Machine-readable audit findings |

## Regulatory context

This section explains how the audit relates to frameworks a governance reviewer is likely to ask about. It is analysis, not legal advice.

**NIST AI RMF 1.0.** The scorecard maps this project's work to specific GOVERN, MAP, MEASURE, and MANAGE subcategories. It is a mapping, not a claim of conformance, and several entries are rated PARTIAL or NOT MET.

**Scope of the fairness analysis.** The audit measures performance disparities across medical specialties, specialty types, and note lengths. These are not protected characteristics, so the results are not a disparate impact analysis and say nothing about discrimination law. Protected-class fairness (for example, by race, sex, or age) could not be evaluated because the dataset has no demographic attributes. That gap is documented and is a precondition for any deployment decision.

**EU AI Act (Regulation (EU) 2024/1689).** Whether a classifier like this is high-risk depends on its intended purpose, not its technology.

- *Article 6(1) and Annex I.* A system is high-risk under Article 6(1) if it is, or is a safety component of, a product covered by the Union legislation listed in Annex I (which includes the Medical Device Regulation, (EU) 2017/745) and that product must undergo third-party conformity assessment. Routing notes to work queues for administrative purposes does not by itself give the software a medical purpose. A use that informed diagnosis or treatment would need to be assessed under the MDR first.
- *Annex III, point 5(d).* Systems used for emergency healthcare patient triage are high-risk. The use documented here excludes triage and patient prioritization. If routed notes determined the order in which patients are seen, this point would need to be reassessed.
- *Article 13.* Its transparency obligations apply to high-risk systems. Under the documented use, this system would likely not be high-risk, so Article 13 would not apply directly. The model card provides comparable disclosure voluntarily.
- *Scope.* The published model is a research artifact that has not been put into service. Article 2(6) and Article 2(8) exclude AI developed solely for scientific research, and research and development before a system is placed on the market or put into service.

**Model cards.** The model card follows the structure proposed in Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., and Gebru, T. (2019). "Model Cards for Model Reporting." *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\* '19)*, 220-229. [doi:10.1145/3287560.3287596](https://doi.org/10.1145/3287560.3287596). Preprint: arXiv:1810.03993 (2018).

## Data and attribution

Clinical notes come from [MTSamples](https://www.mtsamples.com), a collection of sample medical transcription reports, accessed through the HuggingFace dataset [galileo-ai/medical_transcription_40](https://huggingface.co/datasets/galileo-ai/medical_transcription_40). That dataset has no published license, so this repository does not redistribute note text. [`data/test_predictions.csv`](data/test_predictions.csv) holds per-note results with source dataset IDs, word and token counts, and a short hash for detecting duplicate notes, but no text.

## Reproducing the audit

The audit runs from committed files:

```bash
pip install -r requirements.txt
python src/layer4_bias_audit.py      # findings and charts in outputs/
python src/layer5_governance.py      # renders the scorecard markdown from its JSON
```

Layer 3 (SHAP) and the dashboard need note text and the model. Text is rebuilt locally from the source dataset, and the model loads from HuggingFace Hub:

```bash
python scripts/fetch_test_text.py    # writes data/test_set_text.csv (git-ignored)
python src/layer3_shap.py
streamlit run src/layer6_dashboard.py
```

The dashboard runs locally only; there is no hosted demo.

## Repository structure

```
clinical-nlp-fairness-auditor/
├── data/
│   └── test_predictions.csv     # per-note results, no text
├── scripts/
│   ├── build_test_index.py      # source IDs and token counts (run once)
│   └── fetch_test_text.py       # rebuilds note text locally
├── src/
│   ├── layer3_shap.py           # SHAP explanations
│   ├── layer4_bias_audit.py     # subgroup disparity audit
│   ├── layer5_governance.py     # scorecard renderer
│   └── layer6_dashboard.py      # local Streamlit dashboard
├── outputs/                     # findings, charts, scorecard, model card
├── classification_report.txt
├── label_map.json
├── test_metrics.json
└── requirements.txt
```

## About

Built by **Steven Hill**, AI Governance Professional | AIGP | ISO/IEC 42001 Lead Auditor | MS in Artificial Intelligence, Purdue University (Management & Policy track).

- GitHub: [github.com/srhill12](https://github.com/srhill12)
- HuggingFace: [huggingface.co/srhill12](https://huggingface.co/srhill12)
- Related project: [Paint TDS Assistant](https://github.com/srhill12/paint-tds-rag)
