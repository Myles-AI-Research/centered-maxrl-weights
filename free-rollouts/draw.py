"""Draw a native TeX interval plot directly from the locked 25-endpoint family."""
from pathlib import Path
import csv
def main():
    with open('reported/contrasts.csv',encoding='utf8') as f:rows=list(csv.DictReader(f))
    a=[r'\begin{figure}[ht]',r'\centering\setlength{\unitlength}{1pt}\small',r'\begin{picture}(415,151)']
    def label(x,y,s):a.append(r'\put(%.3f,%.3f){\makebox(0,0){%s}}'%(x,y,s))
    def line(x,y,w,vert=False):
        a.append(r'\put(%.3f,%.3f){\line(%s){%.3f}}'%(x,y,'0,1' if vert else '1,0',w))
    for i,goal in enumerate(['p8','p1']):
        off=23+213*i
        def xpos(z):return off+(z+3)*11.5
        label(off+86,142,r'\textbf{Selected for pass@%s}'%goal[1])
        label(off-12,142,'$k$')
        a.append(r'\linethickness{0.3pt}')
        for x in [-3,0,3,6,9,12]:
            label(xpos(x),7,'$%d$'%x)
            a.append(r'\color[gray]{%s}'%('0.37' if x==0 else '0.87'))
            line(xpos(x),16,115,True)
            a.append(r'\color{black}')
        a.append(r'\color[rgb]{%s}\linethickness{1pt}'%('0.00,0.32,0.44' if not i else '0.60,0.22,0.06'))
        for k in range(1,9):
            r=next(r for r in rows if r['goal']==goal and r['control']=='MaxRL' and r['endpoint']=='p'+str(k))
            y=125-14.7*(k-1)
            label(off-12,y,r'\color{black}%d'%k)
            lo,mid,hi=[xpos(float(r[n]))for n in ('low','pp','high')]
            line(lo,y,hi-lo)
            for pt in lo,hi:line(pt,y-2,4,True)
            a.append(r'\put(%.3f,%.3f){\circle*{4.8}}'%(mid,y))
        a.append(r'\color{black}')
    a.extend([r'\end{picture}',r'\caption{Positive minus MaxRL in percentage points at $k$ attempts. Bars are simultaneous 95\% intervals. The vertical line at zero marks a tie. The small sign change on the right is unresolved.}',r'\label{fig:cross}',r'\end{figure}'])
    Path('manuscript/figure.tex').write_bytes(('\n'.join(a)+'\n').encode())
if __name__=='__main__':main()
