"""One prompt and readout for training and scoring: lettered options, one letter read after the prompt.

The system message and JSON layout are those of OpenDecisions' predict_letters.py (MIT), with letters A-Z."""
import json

SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def render(state, question, descriptions):
    """Gemma 4 chat text (thinking off). descriptions: option texts in prompt order."""
    assert 2 <= len(descriptions) <= len(LETTERS), len(descriptions)
    user = json.dumps(
        {
            "evidence": state,
            "criterion": question,
            "options": [{"letter": LETTERS[i], "description": d} for i, d in enumerate(descriptions)],
        },
        ensure_ascii=False,
    )
    return f"<bos><|turn>system\n{SYSTEM}<turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n"


def typed_options(q):
    """(ids, descriptions) of a Jev-style typed question: noul, choice or score."""
    c = q.get("criteria") or {}
    if q["type"] == "noul":
        g = lambda k: c.get(k) or c.get(f"{k}_description") or f"The proposition is {k}."
        o = [("true", g("true")), ("false", g("false"))]
    elif q["type"] == "choice":
        o = [(k, v or k) for k, v in c.items()] if isinstance(c, dict) else [(str(k), str(k)) for k in c]
    else:
        o = [(str(i), t) for i, t in enumerate(c)]
    return [k for k, _ in o], [f"{k}: {t}" for k, t in o]
