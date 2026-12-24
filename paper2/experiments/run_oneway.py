"""Exploratory check (not in the protocol): injected ties seen by the bot only (one-way) vs by both ends (symmetric).
One-way ties remove the path bot - shared genuine account - other bots that symmetric injection creates."""
import sys,json,numpy as np,torch
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import models as M, run_relations as R
torch.set_num_threads(1)
pop,rel,ns,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
data=M.load_population(os.path.join(os.environ.get('DATA_DIR','data'),pop+'.npz')); y=data['y']; n=len(y); orig=M.sym_entries
def ev(name,m,X,d,s,extra=None):
    if extra is None: M.sym_entries=orig
    else:
        def f(dd,mask):
            r,q,t=orig(dd,mask); return np.r_[r,extra[0]],np.r_[q,extra[1]],np.r_[t,np.full(len(extra[0]),rel)]
        M.sym_entries=f
    p=M.e5_eval_logits(name,m,X,d,rel,s).cpu().numpy().argmax(1); M.sym_entries=orig; return p
for s in range(ns):
    sp=M.make_split(y,s); te=sp[2]; B=te[y[te]==1]; H=te[y[te]==0]
    for name in ('e5_gcn_full','e5_sage_full'):
        M.sym_entries=orig; m,X,_=M.train_e5(name,data,sp,s,rel)
        p=ev(name,m,X,data,s); o=dict(pop=pop,rel=data['rel_names'][rel],seed=s,model=name,rec0=p[B].mean(),fpr0=p[H].mean())
        for k in (.5,1.,2.,4.):
            dk,pairs=R.e5_inject(data,rel,te,k,s); P=np.array(sorted(pairs)).T
            a=ev(name,m,X,dk,s); b=ev(name,m,X,data,s,(P[0],P[1]))
            o.update({f'sym{k:g}':a[B].mean(),f'one{k:g}':b[B].mean(),f'symfpr{k:g}':a[H].mean(),f'onefpr{k:g}':b[H].mean()})
        o={a:(round(100*float(b),1) if isinstance(b,np.floating) else b) for a,b in o.items()}
        open(out,'a').write(json.dumps(o)+'\n'); print(json.dumps(o),flush=True)
