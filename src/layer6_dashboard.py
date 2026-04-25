"""
Clinical NLP Fairness Auditor
Layer 6 — Streamlit Dashboard

Five-tab interactive web app that presents the full audit pipeline:
  Tab 1 — Live Prediction    : paste a clinical note, get a specialty prediction
  Tab 2 — SHAP Explanations  : token attribution plots for 4 example scenarios
  Tab 3 — Bias Audit         : subgroup fairness charts and disparity metrics
  Tab 4 — NIST RMF Scorecard : structured governance scorecard
  Tab 5 — Model Card         : full HuggingFace model card

Run from the project root:
    streamlit run src/layer6_dashboard.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical NLP Fairness Auditor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_DIR          = "clinical_nlp_finetuned"
LABEL_MAP_PATH     = "label_map.json"
BIAS_FINDINGS_PATH = "outputs/bias_audit_findings.json"
SHAP_DATA_PATH     = "outputs/shap_data.json"
SCORECARD_PATH     = "outputs/nist_rmf_scorecard.json"
MODEL_CARD_PATH    = "outputs/MODEL_CARD.md"

SHAP_PLOTS = {
    "Correct prediction (Discharge Summary)":
        "outputs/shap_plot_1_Correct_prediction_Discharge_Summary.png",
    "Incorrect prediction (Surgery — over-corrected)":
        "outputs/shap_plot_2_Incorrect_prediction_Surgery_—_over-corr.png",
    "Zero-F1 class (Hematology - Oncology)":
        "outputs/shap_plot_3_Zero-F1_class_Hematology_-_Oncology.png",
    "Best performing class (Pain Management)":
        "outputs/shap_plot_4_Best_performing_class_Pain_Management.png",
}

BIAS_PLOTS = {
    "Per-specialty accuracy":        "outputs/bias_audit_specialty_accuracy.png",
    "Specialty type comparison":     "outputs/bias_audit_specialty_type.png",
    "Note length quartile analysis": "outputs/bias_audit_note_length.png",
    "False negative rate":           "outputs/bias_audit_fnr.png",
}

# ── Load artifacts (cached) ────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model

@st.cache_data
def load_label_map():
    with open(LABEL_MAP_PATH) as f:
        data = json.load(f)
    return {int(k): v for k, v in data["id2label"].items()}, data["label2id"]

@st.cache_data
def load_bias_findings():
    with open(BIAS_FINDINGS_PATH) as f:
        return json.load(f)

@st.cache_data
def load_shap_data():
    with open(SHAP_DATA_PATH) as f:
        return json.load(f)

@st.cache_data
def load_scorecard():
    with open(SCORECARD_PATH) as f:
        return json.load(f)

@st.cache_data
def load_model_card():
    with open(MODEL_CARD_PATH) as f:
        return f.read()

# ── Prediction helper ──────────────────────────────────────────────────────────
def predict(text, tokenizer, model, id2label):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().numpy()
    pred_id = int(np.argmax(probs))
    return pred_id, probs

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hospital.png", width=60)
    st.title("Clinical NLP\nFairness Auditor")
    st.markdown("---")
    st.markdown(
        "**A responsible AI portfolio project**  \n"
        "Fine-tuned DistilBERT + SHAP explainability "
        "+ fairness audit + NIST AI RMF governance"
    )
    st.markdown("---")
    st.markdown("**Author:** Steven Hill  ")
    st.markdown("**Model:** distilbert-base-uncased  ")
    st.markdown("**Classes:** 20 medical specialties  ")
    st.markdown("**Test accuracy:** 0.4186  ")
    st.markdown("**Test macro F1:** 0.4407  ")
    st.markdown("---")
    st.warning(
        "⚠️ This model is a research artifact only. "
        "It is NOT intended for clinical use."
    )

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔬 Live Prediction",
    "🔍 SHAP Explanations",
    "⚖️ Bias Audit",
    "📋 NIST RMF Scorecard",
    "📄 Model Card"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("🔬 Live Prediction")
    st.markdown(
        "Paste a clinical note below and the model will predict its medical specialty. "
        "Confidence scores for all 20 specialties are shown."
    )

    # Sample notes for quick testing
    SAMPLE_NOTES = {
        "Select a sample note...": "",
        "Discharge Summary (should work well)": (
            "DISCHARGE SUMMARY: Patient is a 67-year-old male admitted for congestive "
            "heart failure exacerbation. Hospital course was significant for diuresis "
            "with furosemide, optimization of beta-blocker therapy, and cardiology "
            "consultation. Echocardiogram showed EF of 35%. Patient was discharged "
            "in stable condition with follow-up scheduled with heart failure clinic."
        ),
        "Surgery note (model struggles here)": (
            "OPERATIVE REPORT: Patient underwent laparoscopic cholecystectomy under "
            "general anesthesia. The abdomen was insufflated with CO2 to 15 mmHg. "
            "Four trocars were placed. The gallbladder was identified and dissected "
            "from the liver bed. The cystic duct and artery were clipped and divided. "
            "Specimen was removed via the umbilical port. No complications."
        ),
        "Pain Management (model performs well)": (
            "PAIN MANAGEMENT CONSULTATION: Patient presents with chronic low back pain "
            "rated 7/10, radiating to the left leg consistent with L4-L5 radiculopathy. "
            "MRI demonstrates disc herniation at L4-L5 with neural foraminal narrowing. "
            "Plan: epidural steroid injection, physical therapy referral, and trial of "
            "gabapentin 300mg TID."
        ),
    }

    sample_choice = st.selectbox("Or load a sample note:", list(SAMPLE_NOTES.keys()))
    default_text = SAMPLE_NOTES[sample_choice]

    note_input = st.text_area(
        "Clinical note text:",
        value=default_text,
        height=200,
        placeholder="Paste a clinical note here..."
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        predict_btn = st.button("Predict specialty", type="primary", use_container_width=True)

    if predict_btn and note_input.strip():
        with st.spinner("Running inference..."):
            tokenizer, model = load_model()
            id2label, label2id = load_label_map()
            pred_id, probs = predict(note_input, tokenizer, model, id2label)

        pred_specialty = id2label[pred_id]
        confidence = probs[pred_id]

        # Result header
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Predicted specialty", pred_specialty)
        with col_b:
            st.metric("Confidence", f"{confidence:.1%}")

        # Confidence bar
        if confidence >= 0.6:
            st.success(f"High confidence prediction: {pred_specialty}")
        elif confidence >= 0.35:
            st.warning(f"Moderate confidence — consider human review")
        else:
            st.error(f"Low confidence ({confidence:.1%}) — route to human review")

        # Word count / truncation warning
        word_count = len(note_input.split())
        est_tokens = int(word_count * 0.75)
        if est_tokens > 512:
            st.warning(
                f"⚠️ This note is ~{est_tokens} tokens. "
                "Text beyond 512 tokens was truncated and not seen by the model. "
                "This is a known governance finding — accuracy degrades for long notes."
            )

        # All class probabilities
        st.markdown("#### All specialty probabilities")
        prob_df = pd.DataFrame({
            "Specialty": [id2label[i] for i in range(len(probs))],
            "Probability": probs
        }).sort_values("Probability", ascending=False)

        fig, ax = plt.subplots(figsize=(9, 7))
        colors = ["#2ecc71" if i == 0 else "#3498db" for i in range(len(prob_df))]
        ax.barh(prob_df["Specialty"][::-1], prob_df["Probability"][::-1],
                color=colors[::-1], alpha=0.85)
        ax.set_xlabel("Probability")
        ax.set_title("Prediction confidence across all specialties")
        ax.set_xlim(0, 1)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    elif predict_btn:
        st.warning("Please enter a clinical note.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SHAP EXPLANATIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("🔍 SHAP Token Attributions")
    st.markdown(
        "SHAP (SHapley Additive exPlanations) identifies which words in a clinical note "
        "most influenced the model's prediction. **Green tokens** pushed the prediction "
        "toward the predicted class. **Red tokens** pushed against it."
    )

    st.info(
        "**Regulatory context:** Token-level explainability maps to EU AI Act Article 13 "
        "(transparency requirements for high-risk AI systems) and NIST AI RMF MEASURE 2.2 "
        "(interpretability evaluation)."
    )

    shap_data = load_shap_data()

    scenario_choice = st.selectbox(
        "Select scenario to explain:",
        list(SHAP_PLOTS.keys())
    )

    # Show matching SHAP data
    matching = next(
        (s for s in shap_data if scenario_choice.split("(")[0].strip().lower()
         in s["scenario"].lower()),
        shap_data[0]
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("True specialty", matching["true_label"])
    with col_b:
        st.metric("Predicted specialty", matching["predicted_label"])
    with col_c:
        correct_label = "✅ Correct" if matching["correct"] else "❌ Incorrect"
        st.metric("Result", correct_label)

    # Show the plot
    plot_path = SHAP_PLOTS[scenario_choice]
    if os.path.exists(plot_path):
        st.image(plot_path, use_container_width=True)
    else:
        st.error(f"Plot not found: {plot_path}")

    # Show truncated text
    with st.expander("View note text used for explanation (first 300 words)"):
        st.text(matching["text"])

    # Governance callout
    if "Surgery" in scenario_choice or "Hematology" in scenario_choice:
        st.error(
            "⚠️ **Governance finding:** This is a failure case. "
            "The token attributions show the model is attending to vocabulary "
            "that is shared across multiple specialties, making it unable to "
            "distinguish this specialty reliably. This is a critical risk finding."
        )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — BIAS AUDIT
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("⚖️ Fairness Bias Audit")
    st.markdown(
        "Disaggregated evaluation across subgroups. A model with acceptable overall "
        "accuracy can still cause systematic harm if it performs significantly worse "
        "on specific subpopulations."
    )

    bias = load_bias_findings()
    summary = bias["summary"]

    # Summary metrics row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall accuracy", f"{summary['overall_accuracy']:.1%}")
    col2.metric("Specialty disparity", f"{summary['accuracy_disparity_across_specialties']:.2f}",
                delta="High ⚠️", delta_color="inverse")
    col3.metric("Zero-F1 specialties", len(summary["zero_f1_specialties"]),
                delta="Critical ❌", delta_color="inverse")
    col4.metric("High-FNR specialties", len(summary["high_risk_specialties_fnr_gte_70pct"]),
                delta="Risk ⚠️", delta_color="inverse")

    st.markdown("---")

    # Critical findings callout
    st.error(
        f"**Critical findings:** The model completely fails to identify "
        f"{', '.join(summary['zero_f1_specialties'])} (F1 = 0.00). "
        "These specialties must not be included in any production deployment "
        "without retraining on significantly more data."
    )

    # Governance flags
    with st.expander("📋 All governance flags"):
        for flag in summary["governance_flags"]:
            st.markdown(f"- {flag}")

    st.markdown("---")

    # Plot selector
    plot_choice = st.selectbox("Select analysis:", list(BIAS_PLOTS.keys()))
    plot_path = BIAS_PLOTS[plot_choice]

    if os.path.exists(plot_path):
        st.image(plot_path, use_container_width=True)
    else:
        st.error(f"Plot not found: {plot_path}")

    # Analysis-specific commentary
    commentary = {
        "Per-specialty accuracy": (
            "The 0.9333 accuracy gap between best (Discharge Summary: 93.3%) and worst "
            "(Hematology-Oncology: 0.0%) specialties is the headline governance finding. "
            "This level of disparity would be a hard stop in any responsible deployment review."
        ),
        "Specialty type comparison": (
            "Consultative specialties (0.299 accuracy) significantly underperform "
            "Diagnostic/Administrative specialties (0.640). Consultative notes tend to "
            "be longer and use more general language, making them harder to classify."
        ),
        "Note length quartile analysis": (
            "Q3 notes (medium-long, 414–625 words) show the worst accuracy (0.261), "
            "32 points below Q1 (shortest notes, 0.584). This directly validates the "
            "Layer 1 governance finding that 20.7% note truncation causes systematic harm."
        ),
        "False negative rate": (
            "FNR measures what proportion of true specialty notes the model fails to catch. "
            "Surgery FNR of 91.2% means the model misses 9 out of 10 surgery notes — "
            "a direct consequence of class weighting over-correction."
        )
    }
    st.info(f"**Analysis note:** {commentary[plot_choice]}")

    # NIST mapping
    st.markdown(
        "**NIST AI RMF mapping:** MEASURE 2.5 (bias and fairness across subgroups), "
        "MEASURE 2.6 (robustness under distribution shifts), MANAGE 2.2 (risk documentation)"
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — NIST RMF SCORECARD
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("📋 NIST AI RMF Scorecard")
    st.markdown(
        "Structured alignment with the NIST AI Risk Management Framework (AI RMF 1.0, "
        "January 2023). The four functions — GOVERN, MAP, MEASURE, MANAGE — provide "
        "a comprehensive governance assessment of this AI system."
    )

    scorecard = load_scorecard()

    STATUS_COLORS = {
        "COMPLETED":   "🟢",
        "DOCUMENTED":  "🔵",
        "PARTIAL":     "🟡",
        "NOT STARTED": "🔴"
    }

    for func_name, func in scorecard["functions"].items():
        with st.expander(f"**{func_name}** — {func['description']}", expanded=(func_name == "MANAGE")):
            for sub_id, sub in func["subcategories"].items():
                icon = STATUS_COLORS.get(sub["status"], "⚪")
                st.markdown(f"#### {icon} {sub_id} — {sub['title']} `[{sub['status']}]`")
                evidence = sub["evidence"]
                if isinstance(evidence, str):
                    st.markdown(evidence)
                elif isinstance(evidence, dict):
                    for k, v in evidence.items():
                        if isinstance(v, list):
                            st.markdown(f"**{k}:**")
                            for item in v:
                                st.markdown(f"- {item}")
                        else:
                            st.markdown(f"**{k}:** `{v}`")
                elif isinstance(evidence, list):
                    for item in evidence:
                        st.markdown(f"- {item}")
                st.markdown("---")

    # Download button for scorecard
    with open("outputs/nist_rmf_scorecard.md") as f:
        scorecard_md = f.read()
    st.download_button(
        label="⬇️ Download NIST RMF Scorecard (Markdown)",
        data=scorecard_md,
        file_name="nist_rmf_scorecard.md",
        mime="text/markdown"
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — MODEL CARD
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("📄 Model Card")
    st.markdown(
        "The model card follows the HuggingFace standard format (Mitchell et al., 2018) "
        "and documents intended use, training data, evaluation results, fairness findings, "
        "and ethical considerations. This document is published alongside the model weights "
        "on HuggingFace Hub."
    )

    model_card = load_model_card()
    st.markdown(model_card)

    st.download_button(
        label="⬇️ Download Model Card (Markdown)",
        data=model_card,
        file_name="MODEL_CARD.md",
        mime="text/markdown"
    )
