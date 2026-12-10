"""Three llama-bench passes per profile (pass 1 = ../2026-12-10-profiles-i71360p, passes 2 and 3 here) and the
serve2.py results. Every figure the REPORT quotes comes from this script's output (analysis.txt).
    python3 analyze.py > analysis.txt
"""
import json, statistics as st
P = ['low-power', 'balanced', 'performance']
def cells(f):
    d = {}
    for l in open(f):
        c = [x.strip() for x in l.split('|')]
        if len(c) > 8 and c[1].startswith('gemma'):
            d[(int(c[5]), int(c[6]), c[7])] = float(c[8].split()[0])
    return d
def d(p, n):
    return f'../2026-12-10-profiles-i71360p/{p}' if n == 1 else f'pass{n}/{p}'
def clock(f):
    xs = [l.split() for l in open(f) if len(l.split()) >= 2]
    busy = [int(x[1]) for x in xs if int(x[1]) > 100]
    temps = [int(x[2]) / 1000 for x in xs if len(x) == 3]
    return round(st.mean(busy)), sum(b >= 1500 for b in busy), len(busy), (max(temps) if temps else None)
def rng(v):
    return f"{min(v):.2f}-{max(v):.2f} (mean {st.mean(v):.2f})"
print("== llama-bench, three passes per profile")
allig, allcpu = [], []
for p in P:
    ig, igpp, cpu, cpupp, rat, prat, t16, fa = [], [], [], [], [], [], [], []
    for n in (1, 2, 3):
        g, c = cells(d(p, n) + '/igpu.md'), cells(d(p, n) + '/cpu.md')
        tg = {t: v for (t, f, k), v in c.items() if k == 'tg128'}
        pp = {t: v for (t, f, k), v in c.items() if k == 'pp512'}
        bt = max(tg.values()); bp = max(pp.values())
        ig.append(g[(99, 0, 'tg128')]); igpp.append(g[(99, 0, 'pp512')]); cpu.append(bt); cpupp.append(bp)
        rat.append(g[(99, 0, 'tg128')] / bt); prat.append(g[(99, 0, 'pp512')] / bp); t16.append(tg[16] / tg[4])
        fa.append(g[(99, 0, 'tg128')] / g[(99, 1, 'tg128')])
        cm, c15, nb, tmax = clock(d(p, n) + '/freq.log')
        print(f"{p} pass{n}: iGPU tg {g[(99,0,'tg128')]} pp {g[(99,0,'pp512')]}; CPU tg t4/8/16 {tg[4]}/{tg[8]}/{tg[16]} best {bt}; CPU pp best {bp}; "
              f"iGPU/CPU tg {rat[-1]:.3f}x pp {prat[-1]:.2f}x; GPU mean busy {cm} MHz, {c15} of {nb} busy s at 1500; max pkg temp {tmax}")
    allig += ig; allcpu += cpu
    print(f"  {p}: iGPU tg {rng(ig)}; best CPU tg {rng(cpu)}; iGPU/CPU tg {min(rat):.3f}x-{max(rat):.3f}x; iGPU pp {rng(igpp)}; CPU pp {rng(cpupp)}; "
          f"iGPU/CPU pp {min(prat):.2f}x-{max(prat):.2f}x; t16/t4 {min(t16):.3f}x-{max(t16):.3f}x; fa0/fa1 tg {min(fa):.2f}x-{max(fa):.2f}x")
print(f"all nine passes: iGPU tg {rng(allig)}, max/min {max(allig)/min(allig):.3f}x; best CPU tg {rng(allcpu)}, max/min {max(allcpu)/min(allcpu):.3f}x")

rows = [json.loads(l) for l in open('results.jsonl')]
print("\n== llama-server generation, 3 passes x 2 prompts per arm per profile")
for p in P:
    g = {a: [r['gen_tps'] for r in rows if r['kind'] == 'gen' and r['profile'] == p and r['arm'] == a] for a in ('igpu', 'cpu')}
    tb = [r['temp_before'] for r in rows if r['profile'] == p]; ta = [r['temp_after'] for r in rows if r['profile'] == p]
    fin = {r['finish'] for r in rows if r['kind'] == 'gen' and r['profile'] == p}
    print(f"{p}: iGPU {rng(g['igpu'])} n={len(g['igpu'])}; CPU {rng(g['cpu'])} n={len(g['cpu'])}; iGPU/CPU of means {st.mean(g['igpu'])/st.mean(g['cpu']):.3f}x; "
          f"median {st.median(g['igpu']):.2f} vs {st.median(g['cpu']):.2f}; pkg temp {min(tb)}-{max(ta)} C; finish {fin}")
    for a in ('igpu', 'cpu'):
        for first in ('igpu', 'cpu'):
            v = [r['gen_tps'] for r in rows if r['kind'] == 'gen' and r['profile'] == p and r['arm'] == a and r['first'] == first]
            print(f"    {a} when {first} went first: {rng(v)}")
print("\n== llama-server prompt reading, tokens a second, median of 3 (min-max)")
L = [16, 32, 64, 128, 256, 512, 1024, 2048]
for p in P:
    print(p)
    for n in L:
        v = {a: [r['prompt_tps'] for r in rows if r['kind'] == 'prompt' and r['profile'] == p and r['arm'] == a and r['len'] == n] for a in ('igpu', 'cpu')}
        mi, mc = st.median(v['igpu']), st.median(v['cpu'])
        print(f"  {n:5d}: iGPU {mi:7.2f} ({min(v['igpu']):.2f}-{max(v['igpu']):.2f})  CPU {mc:7.2f} ({min(v['cpu']):.2f}-{max(v['cpu']):.2f})  iGPU/CPU {mi/mc:.2f}x  "
              f"seconds iGPU {n/mi:.2f} CPU {n/mc:.2f}")
    for n in L:
        v = {a: [r['prompt_tps'] for r in rows if r['kind'] == 'prompt' and r['profile'] == p and r['arm'] == a and r['len'] == n] for a in ('igpu', 'cpu')}
        if min(v['igpu']) > max(v['cpu']):
            print(f"  shortest length where every iGPU pass beats every CPU pass: {n}"); break
