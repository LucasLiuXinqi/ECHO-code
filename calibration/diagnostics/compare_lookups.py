"""Lay the lookup curves of several stage 3 output folders side by side, keyed by p_cmd.

Usage: compare_lookups.py [joint] [folder ...]   (folders under calibration/output)
"""
import csv, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from echo.config import OUTPUT_DIR as OUT  # noqa: E402  calibration/output, or $ECHO_CALIBRATION_OUTPUT
joint = sys.argv[1] if len(sys.argv) > 1 else 'index_main'
folders = sys.argv[2:] or [f'{joint}_lookup', f'{joint}_lookup_loaded', f'{joint}_lookup_noload_pushclosed']
curves = {}   # label -> {p_cmd: q}
spread = {}   # label -> {p_cmd: max-min over repeats}
for folder in folders:
    tbl = OUT / folder / f'{joint}_lookup_table.csv'
    if not tbl.exists():
        print(f'(missing {tbl})'); continue
    tag = folder.replace(f'{joint}_lookup', '').strip('_') or 'default'
    for r in csv.DictReader(open(tbl)):
        curves.setdefault(f'{tag}:{r["direction"]}', {})[round(float(r['p_cmd']), 2)] = float(r['q'])
    obs = OUT / folder / f'{joint}_observations.csv'
    reps = {}
    for o in csv.DictReader(open(obs)):
        if o['valid'] == '1':
            reps.setdefault((f'{tag}:{o["direction"]}', round(float(o['p_cmd']), 2)), []).append(float(o['q']))
    for (lab, p), qs in reps.items():
        spread.setdefault(lab, {})[p] = max(qs) - min(qs)
labels = list(curves)
ps = sorted(set.intersection(*(set(c) for c in curves.values())))
print('q (fraction of travel toward closed) per commanded motor fraction p_cmd')
print('p_cmd ' + ''.join(f'{l:>24}' for l in labels))
for p in ps:
    print(f'{p:5.2f} ' + ''.join(f'{curves[l][p]:+24.3f}' for l in labels))
print('\nrepeat spread (max-min of q over repeats), median / max per curve')
for l in labels:
    v = list(spread[l].values()); print(f'  {l:28s} {statistics.median(v):.3f} / {max(v):.3f}')
def diff(a, b):
    return [curves[a][p] - curves[b][p] for p in ps if 0.1 <= p <= 0.9]
print('\nmean difference over p in [0.1, 0.9] (first minus second):')
for a in labels:
    for b in labels:
        if a < b:
            d = diff(a, b); print(f'  {a:26s} - {b:26s} {statistics.mean(d):+.3f} (range {min(d):+.3f} .. {max(d):+.3f})')
