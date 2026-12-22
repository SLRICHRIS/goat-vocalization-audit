"""A20 and A26. Complementary Italian allocations and local placebo contrasts."""
import os
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier

T = Path("audit/tables")
PANEL = ["active_s", "amp_iqr_db", "amp_change_db", "zcr", "centroid_hz",
         "rolloff85_hz", "entropy", "flatness"] + [f"mfcc{i:02d}" for i in range(1,7)]
MODELS = ["Logistic", "Forest"]
N = 216
DRAWS = 50


def train(kind, seed):
    if kind == "Forest":
        return RandomForestClassifier(n_estimators=64, class_weight="balanced", min_samples_leaf=2,
                                      n_jobs=1, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1200, class_weight="balanced"))


def scoring(y, p, wt):
    cm = np.bincount(8*y+p.argmax(axis=1), weights=wt, minlength=64).reshape(8,8)
    return np.mean(2*np.diag(cm)/(cm.sum(1)+cm.sum(0)))


def inputs():
    d = pd.read_csv("followup/tables/exposure_plan.csv")
    a = pd.read_csv("results/IT_calls.csv")
    b = pd.read_csv("extension/tables/italy_design.csv")
    assert np.array_equal(d.file,a.file) and np.array_equal(d.file,b.file)
    assert np.array_equal(d.context,a.context) and np.array_equal(d.group,b.group)
    assert len(d)==4147 and d.file.is_unique
    ok = d.role.isin(["candidate","backbone"])
    assert not b.remove_connected[ok].any()
    assert d.split[ok].eq("training").all()
    assert not set(d.group[d.role=="panel"]) & set(d.group[d.role=="backbone"])
    assert d.split[d.role=="panel"].eq("testing").all()
    assert np.isfinite(a[PANEL].to_numpy()).all()
    return d,a[PANEL].to_numpy()


def intervention():
    d,X = inputs()
    t = np.where(d.role=="panel")[0]
    yall,names = pd.factorize(d.context,sort=True)
    y = yall[t]
    side = d.side.eq("B").astype(int).to_numpy()
    cand = d.role.eq("candidate").to_numpy()
    fixed = d.role.eq("backbone").to_numpy()
    src = 2*d.pair.to_numpy()+side
    st = src[t]
    n = np.bincount(src[cand])
    group = np.bincount(st)
    ng = len(group)
    lab = np.array([np.unique(y[st==g]).item() for g in range(ng)])
    assert len(t)==754 and ng==2*N and np.all(n[::2]==n[1::2]) and np.all(lab[::2]==lab[1::2])
    assert (group>0).all() and (n>0).all()
    weight = 1/group[st]
    src_weights = 1/np.bincount(lab)[lab]/len(names)
    assert np.isclose(src_weights.sum(),1)
    rng = np.random.default_rng(61620)
    rows, links, local, bygroup = [], [], [], []
    for r in range(4):
        # Re-pair the same two sides by class and candidate count, retaining every panel source.
        b = np.arange(1,ng,2)
        if r:
            for label,count in sorted(set(zip(lab,n))):
                m = (lab[b]==label)&(n[b]==count)
                b[m] = rng.permutation(b[m])
        pair = np.empty(ng,dtype=int)
        pair[::2]=np.arange(N)
        pair[b]=np.arange(N)
        assert np.all(n[b]==n[::2]) and np.all(lab[b]==lab[::2])
        for j,k in enumerate(b):
            links.append([r,j,k//2,n[k],names[lab[k]]])
        test_pairs = pair[st]
        for kind in MODELS:
            def predict(mask,seed):
                avail = mask[pair] == (np.arange(ng)%2)
                take = fixed | (cand & avail[src])
                assert take.sum()==1789 and np.array_equal(d.group.iloc[t].isin(d.group[take]),avail[st])
                return train(kind,seed).fit(X[take],yall[take]).predict_proba(X[t])
            signed=[]
            for draw in range(DRAWS):
                mask=np.random.default_rng(812500+r*DRAWS+draw).integers(0,2,N)
                seed=31415+draw
                p,q = predict(mask,seed), predict(1-mask,seed)
                seen = mask[test_pairs]==side[t]
                familiar=np.where(seen[:,None],p,q)
                unseen=np.where(seen[:,None],q,p)
                def brier(f):
                    loss=np.square(f-np.eye(8)[y]).sum(1)
                    return np.bincount(st,weights=loss)/group
                l0,l1=brier(unseen),brier(familiar)
                signed.append(l0-l1)
                rows.append((kind,r,draw,seed,src_weights@l0,src_weights@l1,src_weights@(l0-l1),
                             scoring(y,unseen,weight),scoring(y,familiar,weight)))
                # Local changes test all pairs on the first background for two pairing maps.
                if draw==0 and r<2:
                    for j in range(N):
                        alt=mask.copy()
                        alt[j]=1-alt[j]
                        z=predict(alt,seed)
                        absolute=np.bincount(st,weights=np.abs(z-p).sum(axis=1)*.5)/group
                        own=pair==j
                        other=(lab==lab[2*j])&~own
                        local.append([kind,r,j,names[lab[2*j]],absolute[own].mean(),absolute[other].mean()])
            for k,v in enumerate(np.mean(signed,axis=0)):
                bygroup.append([kind,r,k//2,"AB"[k%2],names[lab[k]],group[k],v])
            print("completed",r,kind,flush=True)
    def save(values,cols,name):
        tab=pd.DataFrame(values,columns=cols.split())
        tab.to_csv(T/name,index=False,float_format="%.12g")
        return tab
    save(links,"map a_pair b_pair n context","20_pairs.csv")
    save(local,"model map pair context own_tv other_tv","26_local.csv")
    save(bygroup,"model map old_pair side context calls brier_gain","20_sources.csv")
    tab=save(rows,"model map draw seed unseen_brier familiar_brier brier_gain unseen_f1 familiar_f1","20_draws.csv")
    summ=[]
    for (model,r),z in tab.groupby(["model","map"]):
        for measure,val in [("Brier",z.brier_gain),("Macro F1",z.familiar_f1-z.unseen_f1)]:
            summ.append([model,r,measure,len(z),val.mean(),val.std()/np.sqrt(len(z)),*val.quantile([.025,.975])])
    save(summ,"model map metric draws mean mcse q025 q975","20_summary.csv")


def check():
    inputs()
    a=pd.read_csv(T/"20_draws.csv")
    s=pd.read_csv(T/"20_sources.csv")
    p=pd.read_csv(T/"20_pairs.csv")
    l=pd.read_csv(T/"26_local.csv")
    assert len(a)==8*DRAWS and len(s)==8*432 and len(l)==4*N
    assert (p.groupby("map").b_pair.nunique()==216).all()
    assert (p.groupby("map").n.sum()==1200).all()
    assert (l.groupby(["map","model"]).pair.nunique()==216).all()
    assert np.allclose(a.brier_gain,a.unseen_brier-a.familiar_brier)
    assert np.allclose(s.groupby(["model","map","context"]).brier_gain.mean().groupby(level=[0,1]).mean(),
                       a.groupby(["model","map"]).brier_gain.mean())
    print("A20 complementary allocations and A26 local controls checked")


if __name__=="__main__":
    if "--check" not in sys.argv:
        intervention()
    check()
