import numpy as np, json, sys
O=sys.argv[1]
P={m:np.load(f'{O}/test_{m}_bal/predictions_test.npz',allow_pickle=True) for m in ['rna','atac','joint']}
print(list(P['rna'].keys()), file=sys.stderr)
y=P['rna']['y']
def pred(m): return P[m]['y_pred'] if 'y_pred' in P[m] else P[m]['pred']
rng=np.random.default_rng(0); out={}
for cmp in ['atac','joint']:
    out[cmp+'_minus_rna']={}
    for c in np.unique(y):
        idx=np.where(y==c)[0]; a=(pred(cmp)[idx]==c).astype(float); b=(pred('rna')[idx]==c).astype(float)
        d=a-b; bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(5000)]
        out[cmp+'_minus_rna'][str(c)]=dict(n=int(len(idx)),recall_cmp=a.mean(),recall_rna=b.mean(),diff=d.mean(),lo=float(np.percentile(bs,2.5)),hi=float(np.percentile(bs,97.5)),cells_gained=int(((a==1)&(b==0)).sum()),cells_lost=int(((a==0)&(b==1)).sum()))
json.dump(out,open(f'{O}/per_class_paired/paired_recall.json','w'),indent=1,default=float)
for k,v in out.items():
    print(k)
    for c,r in v.items(): print(f"  {c:25s} n={r['n']:4d} rna={r['recall_rna']:.3f} cmp={r['recall_cmp']:.3f} diff={r['diff']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] +{r['cells_gained']}/-{r['cells_lost']}")
