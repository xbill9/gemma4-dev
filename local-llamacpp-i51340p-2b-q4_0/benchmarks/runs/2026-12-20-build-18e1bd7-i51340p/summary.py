import json,glob,os
for f in sorted(glob.glob("*.json")):
    if f.startswith("chat"): continue
    n=f[:-5]
    s=[dict((l.split()[0],int(l.split()[1])) for l in open(n+x)) for x in(".swap0",".swap1")]
    sw={k:(s[1][k]-s[0][k])*4//1024 for k in s[0]}
    for r in json.load(open(f)):
        t=f"pp{r['n_prompt']}" if r['n_prompt'] else f"tg{r['n_gen']}"
        print(f"{n:14} {r['build_commit']} t{r['n_threads']:<3} {t:6} {r['avg_ts']:8.2f} ± {r['stddev_ts']:.2f}  swap MiB in/out {sw['pswpin']}/{sw['pswpout']}")
