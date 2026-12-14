"""The tool calls of E2B and E2B with the QAT-base adapter on one pager task of the test set.

    python3 sample.py > sample.txt
"""
import json, os
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../local-llamacpp-3050oem-2b-q4_0/benchmarks/runs/2026-12-12-qlora-agent-e2b-3050oem")
R = [json.loads(l) for l in open(os.path.join(RUN, "tasks.jsonl"))]
t = {(x["arm"], x["session"], x["task"]): x for x in R if x["session"] < 1000}
k = next(k[1:] for k, x in sorted(t.items()) if k[0] == "e2b-lora-qat" and x["kind"] == "pager" and x["right"]
         and not t[("e2b",) + k[1:]]["right"] and 5 <= x["tool_calls"] <= 7)
for a in ["e2b", "e2b-lora-qat"]:
    x = t[(a,) + k]
    print(f"== {a}, seed {k[0]} task {k[1]}: {x['question']}  truth {x['truth']}  answer {x['answer']!r}  right {x['right']}  via {x['via']}")
    for name, args in x["tools"]:
        print(f"  {name}({json.dumps(args)})")
