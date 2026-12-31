import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, StratifiedKFold
plt.show=lambda:None
g={}
for s in [''.join(c['source']) for c in json.load(open('dry_bean.ipynb', encoding='utf-8'))['cells'] if c['cell_type']=='code'][1:]:
    exec(s.replace('joblib.dump','(lambda *a:None)'),g)
X,y=g['X'],g['y']; Xtr,ytr=g['X_train'],g['y_train']; T=g['DecisionTreeClassifier']
dev_X=pd.concat([Xtr,g['X_val']]); dev_y=pd.concat([ytr,g['y_val']])
cv=StratifiedKFold(5,shuffle=True,random_state=42)
print('== CV')
for n,m in [('tree',T(max_depth=10,random_state=42)),('knn',g['make_pipeline'](g['StandardScaler'](),g['KNeighborsClassifier'](29)))]:
    s=cross_val_score(m,dev_X,dev_y,cv=cv,scoring='f1_macro'); print(n,s.round(4),s.mean().round(4),s.std().round(4))
print('== prune')
path=T(random_state=42).cost_complexity_pruning_path(Xtr,ytr)
res=[]
for a in [0,0.0001,0.0002,0.0005,0.001,0.002,0.005]:
    m=T(random_state=42,ccp_alpha=a).fit(Xtr,ytr)
    res.append((a,m.get_depth(),m.get_n_leaves(),g['macro_f1'](m,Xtr,ytr),g['macro_f1'](m,g['X_val'],g['y_val'])))
for r in res: print(np.round(r,4).tolist())
print('== noscale')
for k in range(1,32,2):
    m=g['KNeighborsClassifier'](k).fit(Xtr,ytr); 
    if k in(29,) : print('k29 val',g['macro_f1'](m,g['X_val'],g['y_val']),'test',g['macro_f1'](m,g['X_test'],g['y_test']),g['accuracy_score'](g['y_test'],m.predict(g['X_test'])))
t=g['tree'].tree_
ent=lambda i:-sum(p*np.log2(p) for p in t.value[i][0]/t.value[i][0].sum() if p>0)
l,r=t.children_left[0],t.children_right[0]; e0,el,er=ent(0),ent(l),ent(r); w=(t.n_node_samples[l]*el+t.n_node_samples[r]*er)/t.n_node_samples[0]
print('== entropy',e0,el,er,w,e0-w)
print(Xtr.groupby(ytr)[['MajorAxisLength','Compactness','ShapeFactor1','roundness']].mean().round(4).to_string())
