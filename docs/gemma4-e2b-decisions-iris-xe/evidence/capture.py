import json, os, sys
sys.path.insert(0, os.path.expanduser("~/decisions-api"))
from decide import gemma_jp_qf
from tickets import QUESTIONS, TICKETS
for i in (0, 1):
    gemma_jp_qf(TICKETS[5][0], QUESTIONS)  # fill the prompt cache with the questions
    r = gemma_jp_qf(TICKETS[i][0], QUESTIONS)
    print(TICKETS[i][0])
    for k, a in r["answers"].items():
        p = a.get("probabilities") or {"yes": a["noul"], "no": 1 - a["noul"]}
        print(f"  {k:13s}", "  ".join(f"{o} {v:.3f}" for o, v in p.items()))
    print(f"  {r['latency_s']:.2f} s, {r['usage']['evaluated_input_tokens']} tokens read")
