"""
LLM-generated adverse-action explanations.

Turns a model decision (probability + SHAP factors + counterfactual) into a
plain-English explanation of the kind lending regulation expects — the reasons
a decision was made, and what would most likely change it.

- If GEMINI_API_KEY is set, uses Gemini to write the explanation.
- Otherwise falls back to a deterministic template, so the feature always works.

Nothing here invents facts: the LLM is only allowed to rephrase the factors it
is given.
"""

import os

# Friendly names for the model's raw feature labels (as they arrive from SHAP,
# already Title-Cased, e.g. "Ext Source 2").
FRIENDLY = {
    "Ext Source 2": "external credit score",
    "Ext Source 3": "secondary external credit score",
    "Amt Income Total": "annual income",
    "Amt Credit": "requested loan amount",
    "Amt Annuity": "monthly repayment",
    "Amt Goods Price": "financed goods price",
    "Days Birth": "age",
    "Days Employed": "length of employment",
    "Bureau Loan Count": "number of prior bureau loans",
    "Bureau Overdue Count": "number of overdue loans",
    "Is Thin File": "thin credit file",
}


def friendly_name(name: str) -> str:
    """Map a Title-Cased feature label to plain English; clean up anything unmapped."""
    if name in FRIENDLY:
        return FRIENDLY[name]
    # graceful fallback for features not in the map
    out = name.lower()
    out = out.replace("ext source", "external credit score")
    return out


def _friendly_change(change: str) -> str:
    """Rewrite a counterfactual like 'Decrease Amt Credit by 20%' into
    'decrease the requested loan amount by 20%'."""
    out = change
    for raw, nice in FRIENDLY.items():
        if raw in out:
            out = out.replace(raw, nice)
            break
    out = out.replace("Increase ", "increase the ").replace("Decrease ", "decrease the ")
    return out


def _template_explanation(data: dict) -> str:
    """Deterministic fallback — composes a sentence from the given factors."""
    prob = data["probability"]
    decision = data["decision_label"]
    risk_factors = [f for f in data["top_factors"] if f["direction"] == "risk"][:2]
    safe_factors = [f for f in data["top_factors"] if f["direction"] == "safe"][:2]

    parts = [f"The model estimates a {prob:.1%} default probability ({decision.lower()})."]

    if risk_factors:
        names = " and ".join(friendly_name(f["feature"]) for f in risk_factors)
        parts.append(f"The main factors raising risk are the applicant's {names}.")
    if safe_factors:
        names = " and ".join(friendly_name(f["feature"]) for f in safe_factors)
        parts.append(f"Working in their favour are the {names}.")

    cf = data.get("counterfactual")
    if cf:
        parts.append(
            f"The decision would most likely change if they {_friendly_change(cf['change'])} "
            f"(risk {cf['original_risk']:.0%} → {cf['new_risk']:.0%})."
        )
    return " ".join(parts)


def _build_prompt(data: dict) -> str:
    lines = [
        "You are a lending assistant writing a short, plain-English explanation of a "
        "credit decision for a loan officer. Use ONLY the information below. Do not "
        "invent numbers or reasons. Write 2-3 sentences, neutral and factual, no bullet points.",
        "",
        f"Decision: {data['decision_label']}",
        f"Default probability: {data['probability']:.1%}",
        f"Thin credit file: {'yes' if data['thin_file'] else 'no'}",
        "Top factors (SHAP):",
    ]
    for f in data["top_factors"]:
        direction = "increases risk" if f["direction"] == "risk" else "lowers risk"
        lines.append(f"  - {friendly_name(f['feature'])} ({direction})")
    cf = data.get("counterfactual")
    if cf:
        lines.append(
            f"Smallest change that would flip the decision: {_friendly_change(cf['change'])} "
            f"(risk {cf['original_risk']:.0%} -> {cf['new_risk']:.0%})."
        )
    else:
        lines.append("No single change within 50% would flip the decision.")
    return "\n".join(lines)


def generate_explanation(data: dict, use_llm: bool = True) -> dict:
    """
    Returns {"text": <explanation>, "source": "gemini" | "template"}.
    `data` is the dict the /api/predict endpoint already builds.
    """
    key = os.environ.get("GEMINI_API_KEY")
    if use_llm and key:
        try:
            import google.generativeai as genai

            genai.configure(api_key=key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            # hard timeout so a slow/blocked network can never hang the request
            resp = model.generate_content(
                _build_prompt(data),
                request_options={"timeout": 8},
            )
            text = (resp.text or "").strip()
            if text:
                return {"text": text, "source": "gemini"}
        except Exception:
            pass  # fall through to template on any error (timeout, no network, etc.)
    return {"text": _template_explanation(data), "source": "template"}


if __name__ == "__main__":
    # quick self-test with a sample decision
    sample = {
        "probability": 0.54,
        "decision_label": "High risk — Decline",
        "thin_file": True,
        "top_factors": [
            {"feature": "Ext Source 2", "impact": 0.51, "direction": "risk"},
            {"feature": "Amt Annuity", "impact": 0.37, "direction": "risk"},
            {"feature": "Amt Credit", "impact": 0.40, "direction": "safe"},
        ],
        "counterfactual": {"change": "Decrease Amt Credit by 20%",
                           "original_risk": 0.54, "new_risk": 0.47},
    }
    out = generate_explanation(sample)
    print(f"[{out['source']}] {out['text']}")
