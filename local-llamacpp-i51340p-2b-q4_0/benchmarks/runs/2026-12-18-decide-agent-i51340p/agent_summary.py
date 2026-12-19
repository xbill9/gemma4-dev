"""Agent arms: right answers, time per task, and whether the CPU and iGPU made the same tool calls."""
import json, statistics as st
R = [json.loads(l) for l in open("tasks.jsonl")]
A = {}
for r in R: A.setdefault(r["arm"], {})[(r["session"], r["task"])] = r
for a, x in A.items():
    v = list(x.values()); w = [r["wall_s"] for r in v if "wall_s" in r]
    print(f"{a}: right {sum(r['right'] for r in v)}/{len(v)}, errors {sum('error' in r for r in v)}, no answer {sum(r.get('via') is None for r in v)}, "
          f"median {st.median(w):.1f} s (min {min(w):.1f}, max {max(w):.1f}), total {sum(w)/60:.1f} min, median calls {st.median(r.get('tool_calls', 0) for r in v)}, "
          f"longest prompt {max(max(r.get('prompt_n') or [0]) for r in v)}")
g, c = A["e2b-lora-igpu"], A.get("e2b-lora-cpu", {})
print("iGPU vs CPU, adapter: same answer", sum(g[k].get("answer") == c[k].get("answer") for k in c), "same tool calls", sum(g[k].get("tools") == c[k].get("tools") for k in c), "of", len(c))
for a in A:
    for k, r in A[a].items():
        if not r["right"] and "lora" in a: print(a, k, r["kind"], "truth", r["truth"], "got", r.get("answer"), r.get("error"), "calls", r.get("tool_calls"))
m = [int(l.split()[1]) for l in open("mem-agent.txt") if len(l.split()) == 2]
print("MemAvailable MiB: min", min(m), "median", st.median(m))
