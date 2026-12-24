pi=2748/10199
R={'TS-AGA paper':"""HGT 90.28 87.52 85.35 85.97
SimpleHGN 91.42 88.72 87.40 86.73
BotRGCN 89.60 87.16 85.21 87.07
RGT 89.00 79.26 80.48 78.51
BotMoE 87.45 78.23 79.10 77.78
BSG4Bot 91.27 88.95 83.07 84.94
TMTM 90.44 87.92 87.59 88.28
CAGCL 88.64 79.54 79.71 79.46
BotMGTD 88.85 86.26 85.42 87.44
SeBot 90.46 82.12 82.52 81.73
BotSSCL 80.34 68.33 60.58 78.45
BotCL 88.63 85.81 86.30 85.38
TS-AGA 92.71 90.38 90.49 90.32
GCN(T6) 80.59 73.91 75.98 72.60
GCNa(T6) 81.96 72.98 80.54 70.35
SAGE(T6) 89.31 86.54 86.50 86.58
RGCN(T6) 90.49 87.97 88.10 87.84""",'MPS-Bot paper':"""GCN 85.20 79.09 83.82 77.26
BotRGCN 89.51 86.39 86.94 86.02
RGT 89.53 85.90 88.20 84.28
SimpleHGN 89.33 86.51 86.12 86.94
SEBot 90.40 82.06 81.29 83.03
BotHP 91.10 82.97 84.99 81.06
MPS-Bot 91.22 88.57 88.70 88.46"""}
# macro: P=(p1+p0)/2,R=(r1+r0)/2; solve r1 from R and acc, then implied macro P and F1
for k,t in R.items():
    print(k)
    for l in t.splitlines():
        m,*v=l.split();a,f,p,r=[float(x)/100 for x in v]
        tp=r*pi;fp=tp/p-tp;acc_b=1-fp-(pi-tp)
        # macro
        r1=(a-(1-pi)*2*r)/(pi-(1-pi)); r0=2*r-r1
        TP=r1*pi;FN=pi-TP;TN=r0*(1-pi);FP=(1-pi)-TN
        P=(TP/(TP+FP)+TN/(TN+FN))/2; F=(2*TP/(2*TP+FP+FN)+2*TN/(2*TN+FP+FN))/2
        kb=abs(acc_b-a);km=max(abs(P-p),abs(F-f)) if 0<=r1<=1 and 0<=r0<=1 else 9
        print(f"  {m:10s} acc {a:.4f} | if bot-class: implied acc {acc_b:.4f} (gap {100*kb:4.1f}) | if macro: implied P {P:.3f} F1 {F:.3f} (gap {100*km:5.1f}) -> {'BOT-CLASS' if kb<km and kb<.01 else 'MACRO' if km<.02 else 'unclear'}")
print('HEDGE: feasible under macro at this prevalence?')
import numpy as np
for m,a,f in [('GCN',.8402,.7298),('RGCN',.8706,.8164),('SEBot',.9014,.8335),('RGT',.8749,.8011),('HEDGE',.9108,.8527)]:
    e=1-a;fn=np.linspace(max(0,e-(1-pi)),min(pi,e),2001);fp=e-fn;tp=pi-fn;tn=1-pi-fp
    F1=2*tp/(2*tp+e);M=(F1+2*tn/(2*tn+e))/2
    print(f"  {m:6s} macro range [{M.min():.3f},{M.max():.3f}] bot-F1 range [{F1.min():.3f},{F1.max():.3f}] reported {f}")
