"""
Compare the outputs of several runs of the original TLO with several of the port (both from harness.py).

Usage (from the repo root):
    python starsim_port/compare.py --tlo starsim_port/out/full/tlo_s*.json \
        --port starsim_port/out/full/port_s*.json --md starsim_port/out/full/compare.md

For every scalar output (nested dicts and lists flattened, e.g. `deaths_by_label.Other`, `epilepsy.n_antiep.3`) it
gives the mean of each, the relative difference, and a z-score (Welch's t, as the normal z with the same p-value, since a few seeds give uncertain standard errors), flagging |z| > 3. A
count missing from a run is a zero (e.g. no deaths of that cause); an output missing from every run of one model is
left blank. Also the speed ratio.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def flatten(d, prefix=''):
    """ A nested dict (or list) as a flat dict of `a.b.c` keys """
    items = d.items() if isinstance(d, dict) else enumerate(d)
    out = {}
    for k, v in items:
        key = f'{prefix}{k}'
        if isinstance(v, (dict, list)):
            out.update(flatten(v, key + '.'))
        else:
            out[key] = v
    return out


def load(files):
    """ The flattened outputs of each run (without the timings), and the timings """
    runs = [json.loads(Path(f).read_text()) for f in files]
    timing = [r.pop('timing') for r in runs]
    return [flatten(r) for r in runs], timing


def stats(runs, key):
    """ Mean and standard error over runs of an output (a run without it counts as 0), or None if no run has it """
    if not any(key in r for r in runs):
        return None
    x = np.array([r.get(key, 0) for r in runs], dtype=float)
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return x.mean(), se, len(x)


def welch_z(a, b):
    """ The difference of two means in standard errors, as the normal z with the same p-value as Welch's t (with few seeds, the standard errors are themselves uncertain) """
    from scipy import stats as st
    se = np.hypot(a[1], b[1])
    if np.isclose(b[0], a[0], rtol=1e-9, atol=0): # Equal but for rounding (e.g. the same constant computed twice)
        return 0.0
    if not se > 0:
        return np.inf
    t = (b[0] - a[0]) / se
    df = se**4 / (a[1]**4 / (a[2] - 1) + b[1]**4 / (b[2] - 1)) if a[1] > 0 and b[1] > 0 else max(a[2], b[2]) - 1
    return float(np.sign(t) * st.norm.isf(st.t.sf(abs(t), df)))


def fmt(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ''
    return f'{x:.4g}' if abs(x) < 1e5 else f'{x:.0f}'


def compare(tlo_files, port_files):
    """ The table of comparisons, as rows, and the speed ratios """
    tlo, t_tlo = load(tlo_files)
    port, t_port = load(port_files)
    keys = list(dict.fromkeys(k for r in tlo + port for k in r)) # In order of first appearance
    rows = []
    for key in keys:
        a, b = stats(tlo, key), stats(port, key)
        rel = z = None
        if a and b:
            rel = (b[0] - a[0]) / abs(a[0]) if a[0] else (0.0 if b[0] == 0 else np.inf)
            z = welch_z(a, b)
        flag = '***' if z is not None and abs(z) > 3 else ''
        rows.append([key, fmt(a and a[0]), fmt(b and b[0]), '' if rel is None else f'{rel:+.1%}', fmt(z), flag])
    total = lambda ts: np.mean([t['init'] + t['run'] for t in ts])
    speed = dict(tlo_s=total(t_tlo), port_s=total(t_port))
    speed['ratio'] = speed['tlo_s'] / speed['port_s']
    return rows, speed, (len(tlo), len(port))


def markdown(rows, speed, n):
    head = ['output', f'TLO mean (n={n[0]})', f'port mean (n={n[1]})', 'rel. diff', 'z', '|z|>3']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
    n_flag = sum(1 for r in rows if r[-1])
    lines += ['', f'{n_flag} of {len(rows)} outputs have |z| > 3.', '',
              f'Speed: TLO {speed["tlo_s"]:.1f} s, port {speed["port_s"]:.2f} s per run (init + run): '
              f'the port is {speed["ratio"]:.0f}× faster.']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tlo', nargs='+', required=True, help='the JSON files of the TLO runs')
    parser.add_argument('--port', nargs='+', required=True, help='the JSON files of the port runs')
    parser.add_argument('--md', default=None, help='a Markdown file to write the table to')
    args = parser.parse_args()
    rows, speed, n = compare(args.tlo, args.port)
    widths = [max(len(r[i]) for r in rows + [['output', 'TLO', 'port', 'rel', 'z', '']]) for i in range(6)]
    print('  '.join(h.ljust(w) for h, w in zip(['output', 'TLO', 'port', 'rel', 'z', ''], widths)))
    for r in rows:
        print('  '.join(c.ljust(w) for c, w in zip(r, widths)))
    md = markdown(rows, speed, n)
    print('\n'.join(md.splitlines()[-3:]))
    if args.md:
        Path(args.md).write_text(md)
        print(f'Saved {args.md}')
