"""Recalculate the public aggregate results, using only the standard library.

The original group-level bootstrap cannot be reconstructed from unpaired histograms.
Run verify.py on your own paired run to compute a new bootstrap.
"""
import csv
import hashlib
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DIR = HERE / 'reported'
DEV = (1801, 1802)
TEST = tuple(range(2401, 2407))


def table(name):
    with (DIR / (name + '.csv')).open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def close(x, y):
    if not isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError((x, y))


def key(row):
    return row['method'], int(row['lr']), int(row['temp'])


def main():
    if not __debug__:
        raise SystemExit('Keep assertions enabled')
    for filename, expected in [('lock.json','795327d116ff5999bdc73a2301dbc670d4ecb22e1aba37f8d6a2fb734aafb03b'),
                               ('reported/selection.json','f063e1596157dfe1fbfc7c2da51d23199ebc9b0edf4042048cdaad64723a23b1')]:
        assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest() == expected
    for name, digest in json.loads((HERE/'lock.json').read_bytes()).items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest

    scores = {}
    for r in table('histograms'):
        seed, cell = int(r['seed']), key(r)
        h = [int(r['h'+str(j)]) for j in range(9)]
        n = int(r['n'])
        assert min(h) >= 0 and sum(h) == n == (48 if seed in DEV else 144)
        assert (seed, cell) not in scores
        v = {'b1024': float(r['b1024'])}
        for k in range(1,9):
            subsets = comb(8, k)
            misses = sum(f * comb(8-j, k) for j, f in enumerate(h))
            v['p'+str(k)] = 1 - misses/(subsets*n)
        scores[seed, cell] = v
    assert len(scores) == 144

    def avg(cell, metric, seeds=TEST):
        return mean(scores[s,cell][metric] for s in seeds)

    choices = json.loads((DIR/'selection.json').read_bytes())
    chosen = {}
    for m, data in choices.items():
        grid = sorted((m,round(c['lr']*1e6),round(c['t']*100)) for c in data['grid'])
        assert len(set(grid)) == (2 if m == 'Frozen' else 4)
        for metric in ('p1','p8','b1024'):
            best = max(grid, key=lambda cell: avg(cell,metric,DEV))
            v = data[metric]
            assert best == (m,round(v['lr']*1e6),round(v['t']*100))
            close(avg(best,metric,DEV), v[metric])
            chosen[m,metric] = best
    assert len(chosen) == 15

    for r in table('held-grid') + table('selected'):
        if 'goal' in r:
            assert key(r) == chosen[r['method'],r['goal']]
        for name in ['p'+str(k) for k in range(1,9)] + ['b1024']:
            close(avg(key(r),name), r[name])
    for r in table('overlap'):
        rule = r['setting']
        def settings(method):
            if '-' not in rule:
                return chosen[method,rule]
            return (method, *map(int,rule.split('-')))
        both, pos, unit, zero = [int(r[k]) for k in ('both','positive_only','maxrl_only','neither')]
        assert both+pos+unit+zero == 864
        close(864*avg(settings('Positive'),'p8'), both+pos)
        close(864*avg(settings('MaxRL'),'p8'), both+unit)
        if rule in ('p8','200-55'):
            print(rule, 'covered', both+pos, 'vs', both+unit, 'of 864 paired observations')
    for r in table('matched'):
        cell = int(r['lr']),int(r['temp'])
        for k in ('p1','p3','p8','b1024'):
            close(100*(avg(('Positive',*cell), k)-avg(('MaxRL',*cell), k)), r[k])
    rows = table('contrasts')
    assert len(rows) == 25 and len({r['crit'] for r in rows}) == 1
    for r in rows:
        control, rule, metric = r['control'], r['goal'], r['endpoint']
        x,y = chosen['Positive',rule], chosen[control,rule]
        for s in TEST:
            close(100*(scores[s,x][metric]-scores[s,y][metric]),r['s'+str(s)])
        diff = 100*(avg(x,metric)-avg(y,metric))
        half = float(r['se'])*float(r['crit'])
        close(diff, r['pp'])
        close(diff-half, r['low'])
        close(diff+half, r['high'])
        if control=='MaxRL' and rule==metric:
            print(f'{rule} difference {diff:+.2f} pp, band [{diff-half:+.2f},{diff+half:+.2f}]')
    assert len(table('matched')) == 4
    totals = {r['stage']:r for r in table('aggregate') if r['phase']==r['method']=='all'}
    for k in ('responses','inputs','outputs','slots','groups'):
        assert int(totals['all'][k]) == int(totals['fit'][k]) + int(totals['eval'][k])
    assert int(totals['all']['outputs'])==42016010 and int(totals['all']['responses'])==172992
    print('PASS: 18 settings, 15 choices, 4 matched contrasts, 25 band calculations.')
    print('The standard errors and common critical value are inputs to this aggregate check.')


if __name__ == '__main__':
    main()
