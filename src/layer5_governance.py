"""
Clinical NLP Fairness Auditor
Layer 5: NIST AI RMF scorecard renderer

The scorecard is maintained by hand in outputs/nist_rmf_scorecard.json,
because subcategory mapping and risk ratings are audit judgments, not
computed values. This script renders that JSON to markdown so the two
files cannot drift apart.

The model card (outputs/MODEL_CARD.md) is also maintained by hand and is
published unchanged as the HuggingFace Hub README.

Run from the project root:
    python src/layer5_governance.py
"""

import json
import os

SCORECARD_JSON = os.path.join("outputs", "nist_rmf_scorecard.json")
SCORECARD_MD = os.path.join("outputs", "nist_rmf_scorecard.md")


def render_evidence(evidence, lines):
    if isinstance(evidence, str):
        lines.append(evidence)
    elif isinstance(evidence, list):
        lines.extend(f"- {item}" for item in evidence)
    elif isinstance(evidence, dict):
        for key, value in evidence.items():
            label = key.replace("_", " ").capitalize() if key.islower() else key
            if isinstance(value, list):
                lines.append(f"**{label}:**")
                lines.extend(f"- {item}" for item in value)
            else:
                lines.append(f"**{label}:** {value}  ")


def render(sc):
    lines = [
        "# NIST AI RMF Scorecard",
        "",
        f"**Project:** {sc['project']}  ",
        f"**Author:** {sc['author']}  ",
        f"**Audit date:** {sc['audit_date']}  ",
        f"**Revised:** {sc['revised']}  ",
        f"**Framework:** {sc['framework_version']}",
        "",
        sc["scope_note"],
        "",
        "**Status key:** " + "; ".join(f"`{k}` {v.lower()}" for k, v in sc["status_key"].items()) + ".",
        "",
        "## Revision log",
        "",
    ]
    lines.extend(f"- {entry}" for entry in sc["revision_log"])
    for func_name, func in sc["functions"].items():
        lines += ["", f"## {func_name}"]
        for sub_id, sub in func["subcategories"].items():
            lines += ["", f"### {sub_id}: {sub['title']} `[{sub['status']}]`", ""]
            render_evidence(sub["evidence"], lines)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    with open(SCORECARD_JSON) as f:
        scorecard = json.load(f)
    with open(SCORECARD_MD, "w") as f:
        f.write(render(scorecard))
    print(f"Rendered {SCORECARD_MD}")
