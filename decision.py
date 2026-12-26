"""Single pass over 33 prefix candidates. No reference results or query labels."""
import common
from util import need
import numpy as np
import adaptive as A
from fitting import band_predict
METHODS=('Cap3','DSER33','Plug0_C','Band20_C','FixedB','RawCover','RawCap3',
         'AreaCap3','NoLimit','NoReach','Cap2','Cap4','BaseA')
BUDGETS=(1,2,4,8)
def end(r):return 32 if r['alarm'] else 16
def choose(r,band):
    n=r['n']
    assert len(n)==33
    mass=band_predict(r,band);h=mass.cumsum()
    total=float(h[-1]+max(0.,r['p_total']-sum(r['mass'])))
    dice=2*h/np.maximum(total+n,1.e-15)
    m=32 if r['alarm'] else 16
    j=0
    if h[16]>0:
        j=int(np.argmax((dice[:17]/dice[:17].max()+h[:17]/h[16])*.5))
    e=int(np.argmax((dice+.2*h/max(total,1.e-15))[:m+1]))
    # e <= 16 needs no coverage adjustment here. Such an index can never expand beyond B.
    return j,e
def select(n,j,e,cap=3,require_reach=True):
    return e if (not require_reach or n[j]==n[16]) and n[e]>n[16] and (cap is None or n[e]<=cap*n[16]) else j

def cap_only(r,band):
    n=r['n']
    j,e=choose(r,band)
    i=select(n,j,e)
    return int(n[i]),i,j,e

def controls(r,mdl,area,primary):
    n=r['n'];k,i,j,e=primary
    h=A.choose(r,16,mdl)[0]
    # Same adjusted index as the historical Band20_C when its initial index is below B.
    band=e
    if e<16:
        m=band_predict(r,mdl[1]);c=m.cumsum()
        if c[16]>0:
            t=float(c[-1]+max(0.,r['p_total']-sum(r['mass'])))
            d=2*c/np.maximum(t+n,1.e-15);sl=slice(e,17)
            band=e+int(np.argmax((d[sl]/d[sl].max()+c[sl]/c[16])*.5))
    a,b=choose(r,dict(fallback=True))
    l,u=choose(r,area)
    picks=dict(Cap3=i,DSER33=h,Plug0_C=j,Band20_C=band,FixedB=16,
               RawCover=a,RawCap3=select(n,a,b),AreaCap3=select(n,l,u),
               NoLimit=select(n,j,e,None),NoReach=select(n,j,e,3,False),
               Cap2=select(n,j,e,2),Cap4=select(n,j,e,4),BaseA=0)
    need(tuple(picks)==METHODS and k==n[i] and all(0<=q<=(32 if r['alarm'] else 16) for q in picks.values()),'DECISION')
    return {name:(int(n[q]),int(q)) for name,q in picks.items()}
