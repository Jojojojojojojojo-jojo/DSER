"""Grid construction, support fitting, and query decisions. No evaluation labels here."""
import numpy as np
from fitting import ridge_fit,band_fit,band_predict
from data_lock import need
GRIDS=('Fixed3','Fixed5','Fixed9','Fixed17','Fixed33','Adaptive9','MatchedN','AdaptiveN')
PRIMARY='AdaptiveN'
EXTRA=('Direct9','DirectN','DirectMatched','DirectN_HC','DirectN_Guard','DirectN_NoAdd','DirectN_NoSwap','RawPrefix')
METHODS=('HC','MeanFit','Gate50')+GRIDS+EXTRA

def uniform(a,b,m):
    return a+((b-a)*np.arange(1,m+1,dtype=np.int64)+m//2)//m

def side(a,b,signal):
    # Compare up to 32 equal rank blocks. Emphasize transitions between blocks.
    length=b-a
    if not length:return np.array([a]),1,np.array([a]*4)
    edges=np.r_[a,uniform(a,b,min(32,length))]
    centers=np.diff(signal[edges],axis=0)/np.diff(edges)[:,None]
    jump=np.abs(np.diff(centers,axis=0))@np.array([1.,.5,.5])
    weight=np.diff(edges)/length+2*(np.r_[0.,jump]+np.r_[jump,0.])
    m=min(16,length,2+int(np.ceil(4*jump.sum())))
    def split(n):
        raw=np.interp(np.linspace(0,weight.sum(),n+1)[1:],np.r_[0.,np.cumsum(weight)],edges)
        out=np.floor(raw+.5).astype(np.int64)
        if length>=n:
            prev=a
            for i in range(n):
                prev=out[i]=min(b-n+i+1,max(prev+1,int(out[i])))
        else:out=uniform(a,b,n)
        return out
    return split(m),m,split(4)

class Evidence:
    def __init__(self,seq,arr,cal,p,fixed_only=False):
        self.order=o=seq['order']
        self.size=len(o)
        self.a,self.b,self.c=map(int,seq['steps'][::4])
        self.alarm=seq['alarm']
        self.total=seq['total']
        self.p=p.ravel()[o]
        self.hc=seq['hi'].ravel()[o]
        self.lc=seq['lo'].ravel()[o]
        h,l=(arr[t].ravel()[o].astype(float)/cal[t]['threshold'] for t in ('HC','LC'))
        self.avg=(h+l)*.5
        weak=np.log1p(np.minimum(h,l))
        strong=np.log1p(np.maximum(h,l))
        both=self.hc & self.lc
        # One pass over ranked evidence, no image-sized working arrays per grid.
        self.sums=np.zeros((len(o)+1,6),float)
        for i,x in enumerate((self.p,weak,strong,both,self.hc,np.tanh(strong-weak))):
            np.cumsum(x,dtype=float,out=self.sums[1:,i])
        self.countavg=float(self.p[:self.a].sum()/max(1,self.a))
        if fixed_only:
            self.grids={'Fixed33':(np.r_[self.a,uniform(self.a,self.b,16),uniform(self.b,self.c,16)],16)}
            return
        signal=self.sums[:,[0,3,5]]
        left,m,l4=side(self.a,self.b,signal)
        right,n,r4=side(self.b,self.c,signal)
        self.grids={f'Fixed{2*j+1}':(np.r_[self.a,uniform(self.a,self.b,j),uniform(self.b,self.c,j)],j)
                    for j in (1,2,4,8,16)}
        self.grids.update(Adaptive9=(np.r_[self.a,l4,r4],4),AdaptiveN=(np.r_[self.a,left,right],m),
            MatchedN=(np.r_[self.a,uniform(self.a,self.b,m),uniform(self.b,self.c,n)],m))
        need(np.array_equal(self.grids['Fixed9'][0],seq['steps']),'ANCHOR_MISMATCH')
        need(len(np.unique(self.grids['AdaptiveN'][0]))==len(np.unique(self.grids['MatchedN'][0])),'COUNT_MATCH')
    def record(self,key):
        n,mid=self.grids[key];start=np.r_[0,n[:-1]]
        w=n-start
        v=np.diff(self.sums[np.r_[0,n]],axis=0)
        q=v/np.maximum(w[:,None],1)
        logarea=np.log((n+1)/(self.total+1))
        prob=np.clip(q[:,0],1e-6,1-1e-6)
        z=np.column_stack(((start+n)*.5/max(self.size,1),w/max(self.size,1),logarea,
                           np.log(prob/(1-prob)),q[:,1:4]))
        i=np.arange(len(n)-1)
        pos=np.where(i<mid,(i+.5)/(2*mid),.5+(i-mid+.5)/(2*(len(i)-mid)))
        x=np.column_stack((pos,i>=mid,(w/np.maximum(n,1))[1:],logarea[1:],np.full(len(i),self.a/max(self.size,1)),
                       np.log((q[1:,0]+1e-8)/(self.countavg+1e-8)),q[1:,1:4]))
        x[w[1:]==0]=0;z[w==0]=0
        return dict(n=n,x=x,z=z,mass=v[:,0],alarm=self.alarm,p_total=self.total)
    def support(self,gt):
        g=int(gt.sum());need(g>0,'EMPTY_SUPPORT')
        tp=np.r_[0,np.cumsum(gt.ravel()[self.order],dtype=np.int64)]
        return {key:dict(inputs=self.record(key),gt=g,tp=tp[grid]) for key,(grid,_) in self.grids.items() if key!='Fixed9'}

def fit(rows,original):
    need(len(rows) in (1,2,4,8),'BUDGET')
    models={'Fixed9':original}
    for key in rows[0]:
        items=[r[key] for r in rows]
        y=[]
        for a in items:
            g=a['gt'];hit=a['tp'];x=a['inputs']
            y.append(dict(n=x['n'],x=x['x'],dice=2*hit/(g+x['n']),recall=hit/g))
        models[key]=[ridge_fit(y),band_fit(items)]
    return models

def choose(rec,mid,models):
    init,band=models
    n=np.asarray(rec['n'])
    end=len(n)-1 if rec['alarm'] else mid
    if init['fallback']:lo=mid
    else:
        x=(np.asarray(rec['x'])-init['mu'])/init['scale']
        gains=init['bias']+x.clip(-3,3)@init['coef']
        gains=np.where(np.diff(n)>0,gains,0.)
        lo=int(np.argmax(np.r_[0.,gains[:end].cumsum()]))
    mass=band_predict(rec,band)
    hit=mass.cumsum()
    total=float(hit[-1]+max(0.,rec['p_total']-sum(rec['mass'])))
    dice=2*hit/np.maximum(total+n,1.e-15)
    pick=lo
    if lo<mid and hit[mid]>0:
        sl=slice(lo,mid+1)
        pick=lo+int(np.argmax((dice[sl]/dice[sl].max()+hit[sl]/hit[mid])/2))
    direct=int(np.argmax(dice[:end+1]))
    return pick,direct,total,mass,dice

def plans(ev,rec9,models,extra_n,extra_mass):
    # All outputs are defined by scores before any test annotation is accessed.
    plan={}
    for key,(n,mid) in ev.grids.items():
        rec=rec9 if key=='Fixed9' else ev.record(key)
        j,d,total,mass,ds=choose(rec,mid,models[key])
        plan[key]=(key,j,True,True,False)
        if key=='Fixed9':
            plan['Direct9']=(key,d,True,True,False)
            plan['RawPrefix']=(key,0,True,True,False)
        if key=='MatchedN':plan['DirectMatched']=(key,d,True,True,False)
        if key=='AdaptiveN':
            plan['DirectN']=(key,d,True,True,False)
            plan['DirectN_NoSwap']=(key,d,True,False,False)
            plan['DirectN_NoAdd']=(key,d,False,True,False)
            # Approximate the head's expected hits by intersection counts per band.
            density=mass/np.maximum(np.diff(np.r_[0,n]),1)
            hc_hits=density@np.diff(ev.sums[np.r_[0,n],4])
            hc_score=2*hc_hits/max(total+ev.sums[-1,4],1e-15)
            with_add=(ds[d]*(total+n[d])+2*extra_mass)/max(total+n[d]+extra_n,1e-15)
            plan['DirectN_HC']=(key,d,True,True,bool(hc_score>with_add))
            plan['DirectN_Guard']=(key,d,bool(with_add>=ds[d]),True,False)
    return plan

def order(x):return np.argsort(-x,kind='stable')

def infer(ev,rec9,models,seq,prob,old,stats):
    # Identical exterior as frozen Gate50. It is independent of the chosen prefix.
    ext=np.bitwise_xor(old['MeanFit'],old['Gate50'])
    ext_ids=np.flatnonzero(np.unpackbits(ext,count=prob.size)) if stats['external'] else np.array([],dtype=int)
    need(len(ext_ids)==stats['external'],'EXTERIOR')
    opts=plans(ev,rec9,models,len(ext_ids),float(prob.ravel()[ext_ids].sum()))
    ids=ev.order
    # Match the old row-major tie order even for equal normalized scores.
    row=np.argsort(ids,kind='stable')
    rank=row[order(ev.avg[row])]
    cache={}
    def predict(k,add,swap):
        if (k,add,swap) in cache:return cache[k,add,swap]
        m=(int(np.count_nonzero(rank[:k]>=k))+4)//8 if swap else 0
        out=np.zeros(prob.size,bool);out[ids[:k]]=True
        if m:
            inside=row[row<k];outside=row[row>=k]
            out[ids[inside[order(-ev.avg[inside])[:m]]]]=False
            out[ids[outside[order(ev.avg[outside])[:m]]]]=True
        if add:out[ext_ids]=True
        area=k+(len(ext_ids) if add else 0)
        need(out.sum()==area,'AREA_CHANGE')
        cache[k,add,swap]=np.packbits(out),area,m
        return cache[k,add,swap]
    masks={t:old[t] for t in ('HC','MeanFit','Gate50')}
    meta={t:(-1,-1,-1,0,0,0) for t in masks}
    meta['MeanFit']=('Fixed9',stats['range_step'],stats['kept'],0,0,0)
    meta['Gate50']=('Fixed9',stats['range_step'],stats['kept'],len(ext_ids),0,0)
    for method,(key,j,add,swap,use_hc) in opts.items():
        k=int(ev.grids[key][0][j])
        if use_hc:
            masks[method]=old['HC'];meta[method]=(-1,-1,-1,0,0,1)
        else:
            masks[method],_,m=predict(k,add,swap)
            meta[method]=(key,j,k,len(ext_ids) if add else 0,m,0)
    need(np.array_equal(masks['Fixed9'],old['RankBudget']) and
         meta['Fixed9'][1]==stats['range_step'] and meta['Fixed9'][4]==stats['swaps'],'FROZEN9_DRIFT')
    need(set(masks)==set(METHODS),'METHODS')
    return masks,meta,{t:(n.tolist(),mid) for t,(n,mid) in ev.grids.items()},ids.astype(np.int32),ev.alarm
