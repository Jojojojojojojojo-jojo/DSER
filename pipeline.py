"""Exhaustive resident FP32 lookup; frozen heads and identical downstream rules."""
from runtime import *
import adaptive as A


class Resident:
    def __init__(self,index,device='cuda',block=32768):
        self.blocks=[]
        self.n=index.ntotal
        for j in range(0,index.ntotal,block):
            x=torch.from_numpy(index.reconstruct_n(j,min(block,index.ntotal-j))).to(device)
            self.blocks.append((x,x.square().sum(1)))
        self.bytes=sum((a.numel()+b.numel())*4 for a,b in self.blocks)
    @torch.no_grad()
    def search(self,q):
        x=torch.from_numpy(q).to(self.blocks[0][0].device)
        dist=torch.full((len(x),),float('inf'),device=x.device)
        norm=x.square().sum(1,keepdim=True)
        for v,bn in self.blocks:
            for i in range(0,len(q),1024):
                sl=slice(i,i+1024)
                d=torch.mm(x[sl],v.T).mul_(-2).add_(bn).add_(norm[sl])
                dist[sl]=torch.minimum(dist[sl],d.min(1).values)
        return dist.clamp_min_(0).cpu().numpy()

def match(obj,f,g,idx):
    import faiss
    np.random.seed(0)
    fg=obj.wrapper.compute_background_mask(f,g,threshold=10,masking_type=True) if obj.masking else np.ones(len(f),bool)
    fg=np.asarray(fg,bool).ravel()
    z=np.zeros(len(f),np.float64)
    if fg.any():
        q=np.ascontiguousarray(f[fg],dtype=np.float32)
        faiss.normalize_L2(q)
        z[fg]=idx.search(q)/2
    return z.reshape(g)

def extract(W,src,indices,r,fast,report):
    t=clock()
    pack=[];patches=[]
    for j,(obj,idx) in enumerate(zip(src,indices)):
        nm=('hi_' if j==0 else 'lo_')
        im=obj.rgb(r)
        t=mark(report,nm+'read_ms',t)
        f,g=obj.features(im)
        t=mark(report,nm+'feature_ms',t)
        p=match(obj,f,g,idx) if fast else obj.match(f,g,idx,r)
        t=mark(report,nm+'search_ms',t)
        patches.append(p)
        pack.append(W.to_device(obj,obj.pack(im,f,g,p),'cuda'))
        t=mark(report,nm+'map_ms',t)
    return pack,patches

def render(seq,p,arr,obs,task,cut,k,swap=True,add=True):
    hi,lo=seq['hi'],seq['lo']
    u=np.flatnonzero(hi|lo)
    z=np.zeros(p.shape,bool)
    z.flat[seq['order'][:k]]=True
    if swap and 0<k<len(u):
        avg=sum(arr[t].ravel()[u].astype(float)/task[4]['cal'][t]['threshold'] for t in ('HC','LC'))*.5
        ins=z.ravel()[u]
        m=(int((~ins[A.order(avg)[:k]]).sum())+4)//8
        if m:
            i=np.flatnonzero(ins);o=np.flatnonzero(~ins)
            z.flat[u[i[A.order(-avg[i])[:m]]]]=False
            z.flat[u[o[A.order(avg[o])[:m]]]]=True
    if add:
        import exchange
        pref=(p>=exchange.prefix_cut(task[-1],obs[1]))&(p>0)
        out=pref&~(hi|lo)
        if 2*int(out.sum())>int(pref.sum()):z|=out&(p>cut)
    return binary(z)

def fixed(seq,arr,cal,p,models):
    ev=A.Evidence(seq,arr,cal,p,fixed_only=True)
    rec=ev.record('Fixed33')
    j=A.choose(rec,16,models)[0]
    return int(rec['n'][j]),rec

def prefix(seq,p):
    # RMA formula for smooth=0 on float32 input, same stable ordering, total image mass.
    # Constrain count to [A,C] or [A,B], in addition to using the same U.
    a,b,c=map(int,seq['steps'][::4])
    end=c if seq['alarm'] else b
    q=p.ravel()[seq['order'][:end]].astype(np.float32)
    score=2*np.r_[np.float32(0),q.cumsum()]/(np.float32(p.sum(dtype=np.float64))+np.arange(end+1,dtype=np.float32)+1)
    return a+int(np.argmax(score[a:]))

