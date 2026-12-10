"""Comparisons over the three passes per profile. python3 derived2.py > derived2.txt"""
def cells(f):
    d = {}
    for l in open(f):
        c = [x.strip() for x in l.split('|')]
        if len(c) > 8 and c[1].startswith('gemma'):
            d[(int(c[5]), int(c[6]), c[7])] = float(c[8].split()[0])
    return d
P = ['low-power', 'balanced', 'performance']
def f(p, n, a):
    return f'bench-{p}-{a}.md' if n == 1 else f'bench-pass{n}-{p}-{a}.md'
ig, cp = {}, {}
for p in P:
    ig[p] = [cells(f(p, n, 'igpu'))[(99, 0, 'tg128')] for n in (1, 2, 3)]
    cp[p] = [max(v for (t, fa, k), v in cells(f(p, n, 'cpu')).items() if k == 'tg128') for n in (1, 2, 3)]
old = {'low-power': (20.15, 22.38), 'balanced': (25.30, 21.39), 'performance': (26.18, 26.49)}
for p in P:
    gi, gc = old[p]
    print(f"2026-12-03 {p}: iGPU {gi} {'inside' if min(ig[p]) <= gi <= max(ig[p]) else 'outside'} today's {min(ig[p])}-{max(ig[p])}; "
          f"CPU {gc} {'inside' if min(cp[p]) <= gc <= max(cp[p]) else 'outside'} today's {min(cp[p])}-{max(cp[p])}")
pk = cells('i51340p-performance-igpu.md')[(99, 0, 'tg128')]
print(f"vs i5-1340P performance iGPU tg {pk} (one pass): this laptop {min(ig['performance'])/pk:.3f}x-{max(ig['performance'])/pk:.3f}x")
bal_perf = ig['balanced'] + ig['performance']
print(f"iGPU tg at balanced and performance, six passes: {min(bal_perf)}-{max(bal_perf)}")
cbp = cp['balanced'] + cp['performance']
print(f"best CPU tg at balanced and performance, six passes: {min(cbp)}-{max(cbp)}")
