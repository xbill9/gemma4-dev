"""1-cos between two lengths-<label>.json runs, per length and repetition. usage: lengths_cmp.py <a> <b>"""
import json, sys
import numpy as np
a, b = (json.load(open(f"results/lengths-{x}.json")) for x in sys.argv[1:3])
print(f"{'tokens':>6} {'rep':>3} {'1-cos ' + sys.argv[1] + ' vs ' + sys.argv[2]:>28} {'s ' + sys.argv[1]:>10} {'s ' + sys.argv[2]:>10} {'next query ' + sys.argv[1]:>18}")
for x, y in zip(a, b):
    u, v = np.array(x["emb"]), np.array(y["emb"])
    c = 1 - u @ v / np.linalg.norm(u) / np.linalg.norm(v)
    print(f"{x['tokens']:>6} {x['rep']:>3} {c:>28.1e} {x['seconds']:>10.3f} {y['seconds']:>10.3f} {x['next_query_1mcos']:>18.1e}")
