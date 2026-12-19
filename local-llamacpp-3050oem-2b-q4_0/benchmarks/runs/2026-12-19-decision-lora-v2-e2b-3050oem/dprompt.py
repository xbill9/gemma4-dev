"""One prompt and readout for training and scoring: the October suite prompt (jev-tpu-v5e1 vendor/structured_server.py).

Question and options sit in the system message, the evidence in the user message, and the model turn starts with
"decision:". Labels: yes/no, letters A-Z for choices, digits from 1 for ordered levels. Non-ASCII stays as typed
(the October harness escaped it inside JSON)."""
import json

HEAD = ("Answer a fixed set of questions about the state the user provides. Each question lists its allowed answers; "
        "reply with exactly one label per question.\n\nQuestion decision: ")
TAIL = '\nReply with one line per question, in this order, formatted as "id: label".'
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def labels(kind, n):
    """Label tokens in option order. Yes/no options come as yes, no."""
    if kind == "noul":
        assert n == 2
        return [" yes", " no"]
    if kind == "choice":
        assert 2 <= n <= 26, n
        return [" " + c for c in LETTERS[:n]]
    assert 2 <= n <= 9, n
    return [str(i + 1) for i in range(n)]


def render(kind, state, question, options):
    """Gemma 4 chat text, thinking off. options: (name, description or None) in prompt order."""
    s = HEAD + question.strip() + "\n"
    for (name, desc), lab in zip(options, labels(kind, len(options))):
        lab, d = lab.strip(), str(desc).strip() if desc else ""
        if kind == "choice":
            s += f"  {lab}: {name} ({d})\n" if d else f"  {lab}: {name}\n"
        else:
            s += f"  {lab}: {d}\n" if d else f"  {lab}\n"
    u = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    lead = "decision: " if kind == "score" else "decision:"
    return f"<bos><|turn>system\n{s}{TAIL}<turn|>\n<|turn>user\n{u.strip()}<turn|>\n<|turn>model\n{lead}"


def typed_options(q):
    """(keys, (name, description) list) of a Jev-style typed question."""
    c = q.get("criteria") or {}
    if q["type"] == "noul":
        g = lambda k: c.get(k) or c.get(f"{k}_description")
        return ["true", "false"], [("yes", g("true")), ("no", g("false"))]
    if q["type"] == "choice":
        o = [(str(k), v) for k, v in c.items()] if isinstance(c, dict) else [(str(k), None) for k in c]
        return [k for k, _ in o], o
    return [str(i) for i in range(len(c))], [(str(i), t) for i, t in enumerate(c)]
