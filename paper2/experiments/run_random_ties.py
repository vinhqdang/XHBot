"""Exploratory check (not in the protocol): are random genuine ties read as 'bot' by GCN whoever receives them?
Clean-trained E5 GCN; k x degree ties to random genuine accounts are given to test bots, or to test humans."""
import sys,json,numpy as np,torch
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import models as M, run_relations as R
torch.set_num_threads(1)
pop,rel,ns=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
data=M.load_population(os.path.join(os.environ.get('DATA_DIR','data'),pop+'.npz'))
y=data['y'];n=len(y)
pa,pb=M.undirected_pairs(data['edge_index'],data['edge_type']==rel,n); deg=np.bincount(pa,minlength=n)+np.bincount(pb,minlength=n)
gen=np.flatnonzero(y==0)
def inject(nodes,k,s):
    a=[];b=[]
    for v in nodes:
        m=max(1,int(round(k*deg[v]))); c=np.random.default_rng([s,99991,int(v)]).permutation(gen); c=c[c!=v][:m]
        a+=[int(v)]*len(c); b+=c.tolist()
    d=dict(data); d['edge_index']=np.concatenate([data['edge_index'],np.array([a,b])],1); d['edge_type']=np.concatenate([data['edge_type'],np.full(len(a),rel)]); return d
for s in range(ns):
    sp=M.make_split(y,s); te=sp[2]; B=te[y[te]==1]; H=te[y[te]==0]
    H=np.random.default_rng(s).choice(H,min(len(H),len(B)),replace=False)
    for name in ('e5_gcn_full','e5_sage_full'):
        m,X,_=M.train_e5(name,data,sp,s,rel)
        P=lambda d:M.e5_eval_logits(name,m,X,d,rel,s).cpu().numpy().argmax(1)
        p=P(data); o=dict(seed=s,model=name,bots0=p[B].mean(),hum0=p[H].mean())
        for k in (1.,4.): o[f'bots{k:g}']=P(inject(B,k,s))[B].mean(); o[f'hum{k:g}']=P(inject(H,k,s))[H].mean()
        print(json.dumps({a:(round(100*float(b),1) if isinstance(b,np.floating) else b) for a,b in o.items()}),flush=True)
