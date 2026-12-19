"""Ask the decision adapter one question through llama-server. Needs dprompt.py beside it."""
import json, math, urllib.request
from dprompt import LETTERS, render

T = {"choice": 1.326, "noul": 1.288, "score": 1.25}  # temperatures fitted on 896 rows from held-out sources


def decide(state, question, options, kind="choice", url="http://127.0.0.1:8080"):
    """options: texts in order. Returns {option: probability}."""
    body = {"prompt": render(state, question, options), "n_predict": 1, "temperature": 0, "n_probs": 256}
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    top = json.load(urllib.request.urlopen(req))["completion_probabilities"][0]["top_logprobs"]
    lp = {t["token"]: t["logprob"] for t in reversed(top)}
    z = [lp.get(c, min(lp.values())) / T[kind] for c in LETTERS[: len(options)]]
    e = [math.exp(x - max(z)) for x in z]
    return {o: x / sum(e) for o, x in zip(options, e)}


if __name__ == "__main__":
    ticket = "The app crashes every time I open the invoice page, and I have to send it today."
    for q, opts, kind in (
        ("Which team should own this support ticket?", ["billing: charges and invoices", "technical: the app is broken", "account: login and profile"], "choice"),
        ("Is the customer asking for money back?", ["true: they ask for a refund", "false: they do not"], "noul"),
        ("How urgent is this ticket?", ["0: a question with no deadline", "1: something is wrong", "2: the customer is blocked"], "score"),
    ):
        print(q, {k: round(v, 3) for k, v in decide(ticket, q, opts, kind).items()})
