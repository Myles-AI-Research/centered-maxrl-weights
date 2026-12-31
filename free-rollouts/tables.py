"""Numerical source audit for the five tables in the English supplement."""
from pathlib import Path
import csv,re
def tab(n):
    with open('reported/'+n+'.csv',encoding='utf8') as f:return list(csv.DictReader(f))
def num(line):return [float(x.replace(',','')) for x in re.findall(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[.]\d+',line)]
def check(row,vals,eps=.00501):
    global hits
    observed=num(row)
    assert len(observed)==len(vals) and all(abs(x-y)<eps for x,y in zip(observed,vals)),(row,observed,vals)
    hits+=len(vals)
hits=0
tex=Path('manuscript/paper.tex').read_text()
tables=re.findall(r'\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule',tex,re.S)
assert len(tables)==5
rows=[[s.strip() for s in q.splitlines() if '&' in s]for q in tables]
for row in rows[0]:
    m,*cs=row.split('&')
    r=next(r for r in tab('selected')if r['method']==m.strip() and r['goal']=='p8')
    check(' '.join(cs),([float(r['lr'])/100]if m.strip()!='Frozen' else [])+
          [float(r['temp'])/100]+[float(r[k])*100 for k in ('p1','p3','p8','b1024','plurality')])
for row,ix in zip(rows[1],[0,2,7,8,19,21,23,24,9,16,18]):
    check(' '.join(row.split('&')[-2:]),[float(tab('contrasts')[ix][k])for k in ('pp','low','high')])
for row,r in zip(rows[2],tab('matched')):
    check(row,[float(r['lr'])/100,float(r['temp'])/100]+[float(r[k])for k in ('p1','p3','p8','b1024')])
d=tab('answers')
for row,k in zip(rows[3],['p8','strict8','relaxed','short192p8','short256p8','short320p8']):
    vals=[]
    for m in ('Positive','MaxRL','Frozen'):
        if k=='relaxed':vals.append(100*float(next(r['relaxed8']for r in d if r['method']==m)))
        else:vals.append(100*float(next(r[k]for r in tab('selected')if r['method']==m and r['goal']=='p8')))
    check(' '.join(row.split('&')[1:]),vals)
for row in rows[4]:
    m,*cells=row.split('&')
    a=[r for r in tab('aggregate')if r['phase']=='all' and r['method']==m.strip()]
    r=next(z for z in a if z['stage']=='all')
    fit=next((z for z in a if z['stage']=='fit'),None)
    check(' '.join(cells),[int(fit['outputs']) if fit else 0,int(r['outputs']),int(r['responses']),round(float(r['seconds']))],.00001)
assert list(map(len,rows))==[5,11,4,6,5]
print('PASS',len(rows),'tables,',hits,'numeric cells')
