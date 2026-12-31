"""Reconcile marginal, grid-wide and pilot-excluded costs."""
import csv,itertools,json
from collections import Counter
from analyze import save,RES,M
def main():
    def read(name):
        with (RES/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
    fits=read('training')
    costs=read('costs')
    sums=[]
    for phase,stage,m in itertools.product(('all','dev','held'),('all','fit','eval'),['all']+M):
        batch=[c for c in costs if (m=='all' or c['method']==m) and (stage=='all' or c['stage']==stage) and (phase=='all' or c['phase']==phase)]
        if not batch:continue
        sums.append(dict(phase=phase,stage=stage,method=m,n=len(batch),
                 **{k:sum(int(x[k]) for x in batch) for k in ('groups','responses','inputs','logical_inputs','padded_inputs','outputs','slots','truncated','invalid')},
                 **{k:round(sum(float(x[k]) for x in batch),3) for k in ('seconds','generation','judge','backward')},
                 **{k:max(float(x[k]) for x in batch) for k in ('peak','reserve')}))
    save('aggregate',sums)
    details=[]
    for m in M[:4]:
        for phase in ('all','held','dev'):
            rows=[r for r in fits if (phase=='all' or r['phase']==phase) and r['method']==m]
            details.append(dict(phase=phase,method=m,**{k:sum(int(x[k]) for x in rows)for k in ('steps','groups','no_step','clips','informative','slack',*[f'h{j}'for j in range(9)])},
                     stepmin=min(int(x['steps']) for x in rows),stepmax=max(int(x['steps']) for x in rows)))
    save('fit-detail',details)
    picks=read('selected')
    paths=[]
    for p in picks:
        m=p['method']
        rows=[r for r in costs if r['method']==m and r['phase']=='held' and r['lr']==p['lr'] and (r['stage']=='fit' or r['temp']==p['temp'])]
        paths.append(dict(goal=p['goal'],method=m,lr=p['lr'],temp=p['temp'],
            **{stage+'_'+k:round(sum(float(r[k]) for r in rows if r['stage']==stage),3)
               for stage in ('fit','eval')for k in ('responses','inputs','outputs','slots','seconds','judge')},
            token_cap_outputs=round(float(p['b1024cost'])*6*144,2)))
    save('path-costs',paths)
    for x in sums:
        if x['method']=='all' and (x['phase']=='all' or x['stage']=='all'):print(x)
    for x in details:
        if x['phase']=='all':print(x)
if __name__=='__main__':main()
