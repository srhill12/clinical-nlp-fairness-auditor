## Layer 3 summary — Governance documentation note

| Finding | Detail |
|---|---|
| Explainability method | SHAP PartitionExplainer with text masker |
| Scope | Token-level attribution for predicted class |
| Examples explained | 4 — correct, incorrect, zero-F1, best performer |
| Regulatory relevance | EU AI Act Article 13 (transparency); NIST AI RMF MEASURE function |
| Key observation | Surgery misclassifications show model attending to procedural vocabulary shared with other specialties |
| Governance gap | SHAP approximates — does not guarantee causal explanation; human expert review still required |
