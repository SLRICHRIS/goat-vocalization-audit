"""A26. Paired metadata controls, measured spectral ablation and label exchanges."""
import os
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[k]="1"
import sys
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from exposure import T, PANEL, train
from animals import predict


def load_uk():
    u=pd.read_csv('results/UK_calls.csv')
    q=pd.read_csv('results/UK_near_duplicates.csv').query('contained_flag==1')
    d=u[~u.file.isin(set(q.file_a)|set(q.file_b)) & (u.context!='FoodAnticipation')]
    d=d[d.groupby('animal_id').context.transform('nunique')==2].reset_index(drop=True)
    assert len(d)==232 and d.animal_id.nunique()==10
    return d


def design(task):
    if task=="Italy":
        d=pd.read_csv('results/IT_calls.csv')
        plan=pd.read_csv('extension/tables/italy_design.csv')
        assert d.file.equals(plan.file)
        d=d.merge(pd.read_csv(T/'26_bands.csv.gz'),on="file",validate="one_to_one")
        strict=plan.linked.to_numpy()
        idcol=plan.group
        num=d.file.str.extract(r'\.s(\d+)\.wav$')[0].astype(int).to_numpy()
        assert len(d)==4147
    else:
        d=load_uk()
        idcol=d.animal_id
        num=d.file.str.extract(r'_(\d+)\.wav$')[0].astype(int).to_numpy()
        strict=pd.factorize(idcol,sort=True)[0]
    y,lab=pd.factorize(d.context,sort=True)
    g=pd.factorize(idcol)[0]
    rng=np.random.default_rng(20261226)
    random=strict.copy()
    for i in range(len(lab)):
        random[y==i]=rng.permutation(strict[y==i])
    assert not any(set(g[strict==v]) & set(g[strict!=v]) for v in np.unique(strict))
    return d, y, g, num, {"file":random,"group":strict}


def fit_controls():
    rows=[]
    for task in ['Italy','UK']:
        d,y,g,num,folds=design(task)
        m=y.max()+1
        sets={"Duration":["clip_s"],"Amplitude":["rms_dbfs"],"Audio":PANEL}
        if task=="Italy":
            full=[c for c in d if c.startswith(('b0_','b1_','b2_','b3_'))]
            assert len(full)==8
            sets["All bands"]=full
            for i,tag in enumerate(["0-500","500-1500","1500-4000","4000-8000"]):
                sets[f"Drop {tag}"]=[c for c in full if not c.startswith(f'b{i}_')]
                sets[f"Only {tag}"]=[c for c in full if c.startswith(f'b{i}_')]
        for split,fold in folds.items():
            # The blinded control erases all metadata. Only the fold training prior remains.
            p={k:np.full((len(y),m),np.nan) for k in ['Blinded','Group ID','Filename',*sets]}
            if task=="Italy":
                p["Suffix"]=np.full((len(y),m),np.nan)
                number=d.file.map(lambda s:int(s.split("/")[-1].split(".")[1],36)).to_numpy()
            else:
                number=num
            for i in np.unique(fold):
                tr=np.where(fold!=i)[0]
                te=np.where(fold==i)[0]
                base=np.bincount(y[tr],minlength=m)/len(tr)
                p["Blinded"][te]=base
                h=np.zeros((g.max()+1,m))
                np.add.at(h,(g[tr],y[tr]),1)
                h[h.sum(1)==0]=base
                p["Group ID"][te]=(h/h.sum(1,keepdims=True))[g[te]]
                def nearest(values):
                    dist=np.abs(values[te,None]-values[tr][None,:])
                    tie=(dist==dist.min(axis=1,keepdims=True))
                    return tie.astype(float)@np.eye(m)[y[tr]]/tie.sum(1,keepdims=True)
                if task=="Italy":
                    p["Suffix"][te]=nearest(num)
                p["Filename"][te]=nearest(number)
                for key,cols in sets.items():
                    x=d[cols].to_numpy()
                    # Fully blinded acoustic fits. Row labels only enter model training.
                    model=train("Logistic",26).fit(x[tr],y[tr])
                    p[key][te]=model.predict_proba(x[te])
            for key,v in p.items():
                assert np.allclose(v.sum(1),1)
                for wt,w in [("call",np.ones(len(y))),("group",1/np.bincount(g)[g])]:
                    rows.append([task,split,key,wt,len(y),len(np.unique(g)),
                                 f1_score(y,v.argmax(1),average="macro",sample_weight=w),
                                 np.average((y==v.argmax(1)),weights=w),
                                 np.average(np.square(v-np.eye(m)[y]).sum(1),weights=w)])
    pd.DataFrame(rows,columns="archive split control weight n groups macro_f1 accuracy brier".split()).to_csv(
        T/'26_controls.csv',index=False,float_format='%.12g')


def exchange():
    d=load_uk()
    y=(d.context=='ShortIsolation').astype(int).to_numpy()
    x=d[PANEL].to_numpy()
    g=pd.factorize(d.animal_id,sort=True)[0]
    w=1/d.groupby(['animal_id','context']).file.transform('size').to_numpy()
    rows=[]
    for switches in product([0,1],repeat=10):
        truth=y^np.asarray(switches)[g]
        p=np.empty(len(y))
        for i in range(10):
            tr,te=np.where(g!=i)[0],np.where(g==i)[0]
            p[te]=predict(x,truth,tr,te,w[tr])
        rows.append(['e'+''.join(map(str,switches)),np.average((p>.5)==truth,weights=w),
                     np.average((p-truth)**2,weights=w)])
    pd.DataFrame(rows,columns=['exchange','ba','brier']).to_csv(T/'26_exchange.csv',index=False,float_format='%.14g')


def check():
    d=pd.read_csv(T/"26_controls.csv")
    assert len(d)==88 and d.brier.between(0,2).all() and d.macro_f1.between(0,1).all()
    assert np.allclose(d.query("split=='group' and control=='Blinded'").brier,
                       d.query("split=='group' and control=='Group ID'").brier)
    a=pd.read_csv(T/"26_exchange.csv")
    assert a.exchange.nunique()==len(a)==1024
    assert np.allclose(a.ba,a.ba[::-1])
    assert np.isclose(a.ba[0],pd.read_csv(T/'23_ranges.csv').ba_median[0])
    print("A26 absolute balanced accuracy extremes",np.sum(abs(a.ba-.5)>=abs(a.ba[0]-.5)-1e-12),"/ 1024")


if __name__=="__main__":
    if "--check" not in sys.argv:
        fit_controls()
        exchange()
    check()
