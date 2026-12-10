"""Every ratio and derived figure the article quotes, computed from the files in this directory.
    python3 derived.py > derived.txt
"""
import json

def cells(f):
    d = {}
    for l in open(f):
        c = [x.strip() for x in l.split('|')]
        if len(c) > 8 and c[1].startswith('gemma'):
            d[(int(c[5]), int(c[6]), c[7])] = float(c[8].split()[0])
    return d

def clock(f):
    xs = [int(l.split()[1]) for l in open(f) if len(l.split()) == 2]
    busy = [x for x in xs if x > 100]
    return len(xs), len(busy), round(sum(busy) / len(busy)), sum(x >= 1500 for x in xs)

P = ['low-power', 'balanced', 'performance']
best = {}
for p in P:
    g, c = cells(f'bench-{p}-igpu.md'), cells(f'bench-{p}-cpu.md')
    tg = {t: v for (t, fa, k), v in c.items() if k == 'tg128'}
    pp = {t: v for (t, fa, k), v in c.items() if k == 'pp512'}
    bt = max(tg, key=tg.get); bp = max(pp, key=pp.get)
    best[p] = (g[(99, 0, 'tg128')], tg[bt], g[(99, 0, 'pp512')], pp[bp])
    n, nb, mean, top = clock(f'bench-{p}-freq.log')
    print(f"bench {p}: iGPU tg {g[(99,0,'tg128')]} pp {g[(99,0,'pp512')]}; best CPU tg {tg[bt]} at -t {bt}, best CPU pp {pp[bp]} at -t {bp}")
    print(f"  iGPU/CPU generation {g[(99,0,'tg128')]/tg[bt]:.3f}x, prompt {g[(99,0,'pp512')]/pp[bp]:.2f}x, fa0/fa1 generation {g[(99,0,'tg128')]/g[(99,1,'tg128')]:.2f}x, fa0/fa1 prompt {g[(99,0,'pp512')]/g[(99,1,'pp512')]:.2f}x")
    print(f"  CPU tg -t 4/8/16: {tg[4]} / {tg[8]} / {tg[16]}; -t 16 vs -t 4 {tg[16]/tg[4]:.3f}x")
    print(f"  GPU clock: {n} s logged, {nb} busy, mean busy {mean} MHz, {top} s at 1500")
ig = [best[p][0] for p in P]; cp = [best[p][1] for p in P]
print(f"iGPU generation range {min(ig)}-{max(ig)}, max/min {max(ig)/min(ig):.3f}x")
print(f"best CPU generation range {min(cp)}-{max(cp)}, max/min {max(cp)/min(cp):.3f}x")
for p in P:
    print(f"prompt wait for 2000 tokens at {p}: iGPU {2000/best[p][2]:.1f} s, CPU {2000/best[p][3]:.1f} s (arithmetic)")

rows = [json.loads(l) for l in open('results.jsonl')]
for p in P:
    s = {(r['arm'], r['prompt']): r['gen_tps'] for r in rows if r['profile'] == p}
    gi = (s[('igpu', 'code')] + s[('igpu', 'story')]) / 2; gc = (s[('cpu', 'code')] + s[('cpu', 'story')]) / 2
    print(f"serve {p}: iGPU mean {gi:.2f}, CPU mean {gc:.2f}, iGPU/CPU {gi/gc:.3f}x")

old = {'low-power': (477.90, 20.15, 22.38), 'balanced': (538.17, 25.30, 21.39), 'performance': (537.93, 26.18, 26.49)}
for p in P:
    print(f"vs 2026-12-03 on this laptop, {p}: iGPU prompt {best[p][2]/old[p][0]:.3f}x, iGPU generation {best[p][0]/old[p][1]:.3f}x, best CPU generation {best[p][1]/old[p][2]:.3f}x")
pk_g, pk_c = cells('i51340p-performance-igpu.md'), cells('i51340p-performance-cpu.md')
print(f"vs i5-1340P at performance: iGPU generation {best['performance'][0]/pk_g[(99,0,'tg128')]:.3f}x ({best['performance'][0]} / {pk_g[(99,0,'tg128')]}), prompt {best['performance'][2]/pk_g[(99,0,'pp512')]:.3f}x")
for p in ['low-power', 'quiet', 'balanced', 'performance']:
    n, nb, mean, top = clock(f'i51340p-{p}-freq.log')
    print(f"i5-1340P {p} GPU clock: {nb} busy s, mean busy {mean} MHz, {sum(1 for l in open(f'i51340p-{p}-freq.log') if len(l.split())==2 and int(l.split()[1])>=1400)} s at >=1400")
n, nb, mean, top = clock('ui-freq.log')
print(f"web UI session GPU clock: {nb} busy s, mean busy {mean} MHz, {top} s at 1500")
for p in P:
    s = {(r['arm'], r['prompt']): r['prompt_tps'] for r in rows if r['profile'] == p}
    rs = [s[('cpu', k)] / s[('igpu', k)] for k in ('code', 'story')]
    print(f"serve short prompts (25-30 tokens) {p}: CPU/iGPU prompt reading {min(rs):.2f}x to {max(rs):.2f}x")
