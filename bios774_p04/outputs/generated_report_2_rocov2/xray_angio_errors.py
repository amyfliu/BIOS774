import pandas as pd, numpy as np, json
from statsmodels.stats.proportion import proportion_confint as pc
O='outputs/generated_report_2_rocov2'
e=pd.read_csv(f'{O}/test_img_knn/errors.csv'); obs=pd.read_csv('data/rocov2/obs.csv').set_index('sample_id')
e['caption']=e.sample_id.map(obs.caption)
m=(e.true=='X-ray')&(e.predicted=='Angiography')
print(m.sum(),'xray->angio; mean conf',e[m].confidence.mean(), 'conf>=0.9:',(e[m].confidence>=0.9).sum())
kw=lambda s:s.str.contains('angio|DSA|subtract|contrast|venogra|arteriogra|catheter|stent|embol',case=False)
print('captions with vascular words, xray->angio:',kw(e[m].caption).sum(),'of',m.sum())
t=obs[(obs.split=='test')&(obs.label=='X-ray')]
print('all test X-ray with vascular words:',kw(t.caption).sum(),'of',len(t))
for c in e[m].caption.head(12):print(' -',c[:140])
print('other errors');
for _,r in e[~m].head(12).iterrows():print(r.true,'->',r.predicted,r.confidence,r.caption[:110])
res={}
p=json.load(open(f'{O}/test_img_knn/classify_metrics.json'))['per_class']
for k,v in p.items():
    n=v['support'];x=round(v['recall']*n);res[k]=[n,x]+list(map(float,pc(x,n,method='wilson')))
json.dump(res,open(f'{O}/test_img_knn/recall_wilson_ci.json','w'),indent=1);print(res)
