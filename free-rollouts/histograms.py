"""Reduce a new run's local groups to public-format frequency tables.

Run after analyze.py. The output never lists a question, outcome sequence or token.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

def dump(folder, name, rows):
    with (folder / (name+'.csv')).open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def reduce_groups(source, dest):
    bins = defaultdict(Counter)
    budget = defaultdict(float)
    paired = defaultdict(dict)
    choices = json.loads((source / 'records/choices.json').read_text())
    with (source / 'results/groups.csv').open(encoding='utf8') as fp:
        for r in csv.DictReader(fp):
            phase, seed, method = r['phase'], int(r['seed']), r['method']
            lr, t = int(r['lr']), int(r['temp'])
            key = phase, seed, method, lr, t
            h = 8*float(r['p1'])
            assert 0 <= h <= 8 and h.is_integer()
            bins[key][int(h)] += 1
            budget[key] += float(r['b1024'])
            if phase == 'held' and method in ('MaxRL', 'Positive'):
                paired[seed, r['id']][method,lr,t] = int(h > 0)
    out = []
    for key, counts in sorted(bins.items()):
        phase, seed, method, lr, t = key
        n = counts.total()
        assert n == (48 if phase == 'dev' else 144)
        out.append(dict(phase=phase, seed=seed, method=method, lr=lr, temp=t,
                        n=n, **{'h'+str(k):counts[k] for k in range(9)},
                        b1024=budget[key]/n))
    dump(dest,'histograms',out)
    compare=[]
    for name in ('p8','p1','b1024','200-55','200-90','800-55','800-90'):
        def cell(m):
            if '-' in name:
                a,t=map(int,name.split('-'))
            else:
                c=choices[m][name]
                a,t=round(c['lr']*1e6),round(c['t']*100)
            return m,a,t
        joint=Counter()
        disagreements=set()
        for (_,q),cases in paired.items():
            x=cases[cell('Positive')]
            y=cases[cell('MaxRL')]
            joint[x,y]+=1
            if x!=y:disagreements.add(q)
        assert joint.total()==864
        compare.append(dict(setting=name, both=joint[1,1],positive_only=joint[1,0],
                            maxrl_only=joint[0,1],neither=joint[0,0],
                            distinct_disagreements=len(disagreements)))
    dump(dest,'overlap',compare)

if __name__=='__main__':
    reduce_groups(Path('.'), Path('results'))
