import json, statistics as s, collections
rows = [json.loads(l) for l in open("threads.jsonl")]
d = collections.defaultdict(list)
for r in rows: d[r["threads"]].append(r)
print("thread sweep, code prompt, 64 tokens, 3 passes")
for t in sorted(d):
    dec = [r["decode_tok_s"] for r in d[t]]; pp = [r["prompt_tok_s"] for r in d[t]]
    print(f"  {t:2d} threads decode {dec} median {s.median(dec)}  prompt {pp} median {s.median(pp)}")
res = [json.loads(l) for l in open("results.jsonl")]
print("256 tokens, best threads")
for p in ("code", "story"):
    rr = [r for r in res if r["prompt"] == p]
    dec = [r["decode_tok_s"] for r in rr]
    print(f"  {p}: threads {rr[0]['threads']} prompt_tokens {rr[0]['prompt_tokens']} new {[r['new_tokens'] for r in rr]} decode {dec} min {min(dec)} max {max(dec)} median {s.median(dec)}"
          f" first_token_s {[r['first_token_s'] for r in rr]} identical replies {len({r['reply'] for r in rr})==1}")
print("peak_rss_mib max", max(r["peak_rss_mib"] for r in rows + res))
print("load_s", min(r["load_s"] for r in rows + res), "-", max(r["load_s"] for r in rows + res))
print("pkg temp C", min(r["pkg_temp_c_before"] for r in rows + res), "-", max(r["pkg_temp_c_after"] for r in rows + res))
print("profiles", sorted({r["platform_profile"] for r in rows + res}))
print("versions", sorted({(r["unsloth"], r["transformers"], r["torch"]) for r in rows + res}))
