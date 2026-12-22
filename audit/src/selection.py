"""Paired, nested model selection and retraining. Run from the repository root."""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

warnings.simplefilter("error", ConvergenceWarning)
T = Path("audit/tables")
PANEL = ["active_s", "amp_iqr_db", "amp_change_db", "zcr", "centroid_hz",
         "rolloff85_hz", "entropy", "flatness", *[f"mfcc{i:02d}" for i in range(1, 7)]]
MODELS = ["Logistic14", "Logistic7", "Forest14", "ExtraTrees7"]
SPECIES = ["Cow/cattle", "Goat", "Horse", "Pig", "Przewalski's horse", "Sheep", "Wild boar"]
UK, IT = "UK paired", "Italy"
TASKS = SPECIES + [UK, IT]
EXTERNAL = "New archive"
REPS, BOOT, STRESS = 3, 256, 12
SPLIT, SEED = 190037, 300071


def save(name, rows):
    z = pd.DataFrame(rows)
    gz = name.endswith(".gz")
    z.to_csv(T / (name if gz else name+".csv"), index=False, float_format="%.11g",
             compression={"method": "gzip", "mtime": 0} if gz else None)


def components(df):
    """Components of the measured identical excerpt graph."""
    pair = pd.read_csv("results/IT_integrity_pairs.csv")
    assert len(pair) == 437 and pair.identical_run_s.min() >= .25
    idx = dict(zip(df.file, range(len(df))))
    x = np.arange(len(df))
    for a,b in zip(pair.file_a, pair.file_b):
        x[x == x[idx[a]]] = x[idx[b]]
    for a,b in zip(pair.file_a, pair.file_b):
        assert x[idx[a]] == x[idx[b]]
    return x


@lru_cache(maxsize=None)
def data(task):
    if task == EXTERNAL:
        d = pd.read_csv(EXTERNAL_PATH, dtype={"file":str,"group":str,"label":str})
        if d[["file","group","label"] + PANEL].isna().any().any() or not d.file.is_unique:
            raise ValueError("Require unique recordings with groups, labels and complete features")
        if "sha256" in d and (d.sha256.isna().any() or d.groupby("sha256").group.nunique().max()>1):
            raise ValueError("Hash missing or shared across test groups")
        if d.groupby("label").group.nunique().min()<4 or d.label.nunique()<2:
            raise ValueError("Need at least two labels and at least four groups per label")
        group = d.group
        y = d.label
        alt = None
    elif task == IT:
        d = pd.read_csv("results/IT_calls.csv").merge(pd.read_csv("results/IT_groups.csv"),
                on=["file", "sha256", "context", "split"], validate="one_to_one")
        group = d.linked_group
        y = d.context
        alt = components(d)
        assert len(d) == 4147 and group.nunique() == 849
        assert pd.DataFrame({"g":group, "a":alt}).groupby("a").g.nunique().max() == 1
    elif task == UK:
        d = pd.read_csv("results/UK_calls.csv")
        q = pd.read_csv("results/UK_near_duplicates.csv").query("contained_flag == 1")
        d = d.loc[~d.file.isin(set(q.file_a) | set(q.file_b)) &
                  (d.context != "FoodAnticipation")]
        d = d[d.groupby("animal_id").context.transform("nunique") == 2]
        group = d.animal_id
        y = d.context
        assert len(d) == 232 and group.nunique() == 10
        alt = None
    else:
        df = pd.read_csv("extension/tables/species_features.csv")
        d = df[(df.species==task) & df.kept]
        group = d.animal_id
        y = d.valence
        alt = None
    x = d[PANEL].to_numpy()
    assert np.isfinite(x).all() and d.file.is_unique
    names, y = np.unique(y, return_inverse=True)
    gnames, g = np.unique(group, return_inverse=True)
    return x, y, g, alt, names, gnames, d.file.to_numpy()


class Unsupported(Exception):
    pass


def split_groups(group, y, n, rng):
    """Uniform shuffles of whole groups, conditional on both labels in every fold."""
    ids, k = np.unique(group, return_inverse=True)
    c = int(y.max()+1)
    for _ in range(10000):
        fold = (rng.permutation(len(ids)) % n)[k]
        if np.all(np.bincount(c*fold + y, minlength=n*c) > 0):
            return fold
    raise Unsupported("no_supported_split")


@lru_cache(maxsize=48)
def partition(task, seed):
    _, y, g, alt, *_ = data(task)
    rng = np.random.default_rng(seed)
    outer = split_groups(g,y,4,rng)
    masks = []
    for f in range(4):
        d = outer != f
        assert not set(g[d]) & set(g[~d])
        block = split_groups(g[d], y[d], 3, rng)
        file = block.copy()
        for j in np.unique(y):
            idx = y[d] == j
            file[idx] = rng.permutation(block[idx])
            assert np.array_equal(np.bincount(file[idx]),np.bincount(block[idx]))
        design = {"file":file, "strict":block}
        if alt is not None:
            design["excerpt"] = split_groups(alt[d], y[d], 3, rng)
        masks.append(design)
    return outer,masks


def weights(g, freq):
    return freq[g] / np.bincount(g)[g]


def probabilities(x, y, mult, xt, classes, seed):
    """Fit all candidates to this training split only. Zero-weight rows are absent."""
    c = np.bincount(y, weights=mult, minlength=classes)
    if c.min() == 0:
        raise Unsupported("missing_training_class")
    w = mult / (classes * c[y])
    mu = w @ x
    sd = np.sqrt(w @ ((x-mu)**2))
    sd[sd < 1e-12] = 1
    a, b = (x-mu)/sd, (xt-mu)/sd
    # With each feature standardized, rank the class-balanced between-class variance.
    means = np.stack([classes * (w[y==j] @ a[y==j]) for j in range(classes)])
    top = np.argsort(-np.sum(means**2,axis=0), kind="stable")[:7]
    l1 = LogisticRegression(C=.1, max_iter=1000, tol=1e-6)
    l2 = LogisticRegression(C=1., max_iter=1000, tol=1e-6)
    # No tree bootstrap: cluster multiplicity enters as observation weight.
    settings = dict(n_estimators=16, min_samples_leaf=2, max_features="sqrt",
                    bootstrap=False, n_jobs=1, random_state=seed)
    rf = RandomForestClassifier(**settings)
    et = ExtraTreesClassifier(**settings)
    ret = []
    for model, cols in [(l1,slice(None)), (l2,top), (rf,slice(None)), (et,top)]:
        model.fit(a[:,cols], y, sample_weight=100*w)
        ret.append(model.predict_proba(b[:,cols]))
    return np.array(ret), ",".join(str(int(j)) for j in top)


def scores(y,p,w,threshold=None):
    """Unscaled sum Brier loss, macro F1 over all classes, weighted per unit."""
    c = p.shape[1]
    if c == 2:
        h = (p[:,1]>threshold).astype(int)
    else:
        h = p.argmax(axis=1)
    cm = np.bincount(y*c+h, weights=w, minlength=c*c).reshape(c,c)
    assert w.sum()>0
    den = cm.sum(0)+cm.sum(1)
    f1 = np.divide(2*np.diag(cm),den,out=np.zeros(c),where=den>0).mean()
    return f1, np.average(((p-np.eye(c)[y])**2).sum(axis=1),weights=w)


def best(scores_):
    return max(range(len(scores_)), key=lambda k: (scores_[k][0],-scores_[k][1],-k))


def choose(train, fold, x,y,g, freq,c,seed):
    pred = np.empty((len(MODELS),len(train),c))
    seen = 0
    for k in range(3):
        ids, hold = train[fold!=k], train[fold==k]
        if len(hold):
            pred[:,fold==k],_ = probabilities(x[ids],y[ids],freq[g[ids]],x[hold],c,seed+k)
            seen += np.isin(g[hold], g[ids]).sum()
    assert np.allclose(pred.sum(axis=-1), 1.)
    w = weights(g[train],freq)
    sel = []
    for pr in pred:
        # The first cutoff wins exact ties. Binary p refers to the second sorted class.
        opts = [(*scores(y[train],pr,w,t), t) for t in ([.5,.35,.65] if c==2 else [0.])]
        sel.append(opts[best(opts)])
    return sel, seen/len(train)


def evaluate(task, split_seed, model_seed, freq, detail=False):
    x,y,g,_,names,_,_ = data(task)
    c = len(names)
    outer, masks = partition(task,split_seed)
    rows, detail_rows, ranks = [],[],[]
    eligible = freq[g]>0
    if np.bincount(y[eligible], minlength=c).min()==0:
        raise Unsupported("missing_scoring_class")
    predictions = {p:np.zeros((len(y),c)) for p in masks[0]}
    cuts = {p:np.zeros(len(y)) for p in masks[0]}
    for f,design in enumerate(masks):
        tr = (outer!=f) & eligible
        te = (outer==f) & eligible
        ix = np.flatnonzero(tr)
        if not te.any():
            continue
        # Never use held-out labels for inner selection.
        picks = {}
        for p,fold in design.items():
            inner = fold[eligible[outer!=f]]
            if len(np.unique(inner))<2:
                raise Unsupported("insufficient_inner_folds")
            sel,share = choose(ix,inner,x,y,g,freq,c,model_seed+f*10)
            if p=="strict":
                assert share==0
            picks[p]=(sel,best(sel),share)
        fitted, cols = probabilities(x[tr],y[tr],freq[g[tr]],x[te],c,model_seed+f*10+3)
        for p,(sel,pick,share) in picks.items():
            predictions[p][te] = fitted[pick]
            cuts[p][te] = sel[pick][2]
            if detail:
                w=weights(g[te],freq)
                ou = [scores(y[te],pr,w,res[2]) for pr,res in zip(fitted,sel)]
                for j,(res,test) in enumerate(zip(sel,ou)):
                    detail_rows.append(dict(task=task,fold=f,policy=p,model=MODELS[j],selected=int(j==pick),
                        threshold=res[2],shared_fraction=share,inner_f1=res[0],inner_brier=res[1],
                        outer_f1=test[0],outer_brier=test[1],regret=max(t[0] for t in ou)-test[0],
                        outer_units=len(np.unique(g[te])),outer_calls=te.sum(),ranked_columns=cols))
        if detail:
            a,b = [np.array([v[0] for v in picks[p][0]]) for p in ("file","strict")]
            r = np.triu_indices(len(a),1)
            cross = (a[:,None]-a)[r]*(b[:,None]-b)[r]
            ranks.append(dict(task=task,fold=f,kendall=kendalltau(a,b).statistic,
                reversals=int((cross<0).sum()),ties=int((cross==0).sum()),
                choice_changed=int(picks["file"][1]!=picks["strict"][1])))
    for p in predictions:
        px = predictions[p][eligible]
        assert np.allclose(px.sum(axis=1),1)
        for how,wt in [("unit", weights(g,freq)),("call",freq[g])]:
            val,brier=scores(y[eligible],px,wt[eligible],cuts[p][eligible])
            rows.append(dict(task=task,policy=p,weight=how,f1=val,brier=brier))
    return rows,detail_rows,ranks,predictions,cuts


def refit(item):
    task,kind,j = item
    x,y,g,*_=data(task)
    split, seed = SPLIT,SEED
    freq = np.ones(1+g.max(),int)
    if kind=="cluster":
        ids = np.random.default_rng(270001+j).integers(0,len(freq),len(freq))
        freq = np.bincount(ids,minlength=len(freq))
    elif kind=="split":
        split+=500+j
    elif kind=="model":
        seed+=500+j
    row = dict(task=task,source=kind,draw=j,units=(freq>0).sum(),status="ok")
    try:
        rows=evaluate(task,split,seed,freq)[0]
        for r in rows:
            if r["weight"]=="unit":
                for stat in ("f1","brier"):
                    row[r["policy"]+"_"+stat] = r[stat]
        for stat in ("f1","brier"):
            row["delta_"+stat]=row["strict_"+stat]-row["file_"+stat]
    except (Unsupported,ConvergenceWarning) as exc:
        row["status"] = str(exc).splitlines()[0]
    return row


def refits(jobs):
    work = [(t,k,j) for t in (UK,"Goat") for k,n in
            [("cluster",BOOT),("model",STRESS),("split",STRESS)] for j in range(n)]
    with ProcessPoolExecutor(jobs) as ex:
        d=pd.DataFrame(list(ex.map(refit,work,chunksize=2)))
    summarize_refits(d)


def summarize_refits(d):
    save("27_draws",d)
    # Match the precision available from released tables when computing summaries.
    d=pd.read_csv(T/"27_draws.csv")
    ss=[]
    for (task,k), sub in d.groupby(["task","source"]):
        ok=sub.query("status=='ok'")
        for stat in ["delta_f1","delta_brier"]:
            q=ok[stat].quantile([.025,.5,.975])
            ss.append(dict(task=task,source=k,metric=stat,n=len(sub),valid=len(ok),
                lo=q.iloc[0],median=q.iloc[1],hi=q.iloc[2],mean=ok[stat].mean(),sd=ok[stat].std()))
    save("27_variability",ss)


def one_trial(item):
    task,j = item
    x,y,g,_,names,_,_ = data(task)
    freq = np.ones(1+g.max(), int)
    rows,details,ranks,pr,cuts = evaluate(task,SPLIT+j,SEED,freq,True)
    outer, masks = partition(task,SPLIT+j)
    preds = []
    for p,a in pr.items():
        # Numeric indices are defined by data() and are stable for pinned tables.
        dt=pd.DataFrame(dict(task=task, rep=j, policy=p, row=np.arange(len(y)), fold=outer,
                             unit=g, y=y, threshold=cuts[p]))
        for i in range(len(names)):
            dt[f"p{i}"]=a[:,i]
        preds.append(dt)
    for record in rows+details+ranks:
        record["rep"]=j
    return rows,details,ranks,pd.concat(preds,ignore_index=True)


def nested(jobs):
    trials=[(t,j) for t in TASKS for j in range(REPS)]
    rows,details,ranks,pr=[],[],[],[]
    with ProcessPoolExecutor(jobs) as ex:
        for a,b,c,d in ex.map(one_trial,trials):
            rows.extend(a)
            details.extend(b)
            ranks.extend(c)
            pr.append(d)
    allp=pd.concat(pr,ignore_index=True)
    save("19_predictions_animals.csv.gz",allp[allp.task!=IT].dropna(axis=1))
    for j,frame in allp[allp.task==IT].groupby("rep"):
        save(f"19_predictions_it{j}.csv.gz",frame)
    save("19_outer",rows)
    save("19_candidates",details)
    save("19_ranks",ranks)
    d=pd.DataFrame(details)
    f=d.groupby(["task","policy","model"]).selected.agg(["sum","size","mean"]).reset_index()
    f.columns=["task","policy","model","wins","folds","frequency"]
    save("19_choices",f)
    k=pd.DataFrame(ranks).groupby("task").agg(
        kendall=("kendall","mean"),distinct=("choice_changed","sum"),
        reversals=("reversals","sum"),ties=("ties","sum"),folds=("fold","size")).reset_index()
    save("19_rank_summary",k)


def previous():
    # A descriptive re-read of the earlier held-out species gap predictions.
    est = pd.read_csv("followup/tables/estimator_predictions.csv").query(
        'k==5 and method in ["Zero","Graph","Mean"]')
    old=pd.read_csv("extension/tables/species_scores.csv")
    equal=pd.read_csv("extension/tables/species_equal_id.csv")
    r=[]
    for method in ["Zero","Graph","Mean"]:
        for task in SPECIES:
            d=est[(est.species==task)&(est.method==method)].set_index("model")
            a=old[old.species==task].set_index("model")
            assert np.allclose(d.loc[a.index].id_f1,a.id_f1)
            choices=["Logistic","ExtraTrees"]
            chosen=d.loc[choices].corrected_f1.idxmax()
            r.append(dict(task=task,rule=method,choice=chosen,actual_best=d.id_f1.idxmax(),
                lost_f1=d.id_f1.max()-d.loc[chosen,"id_f1"],gap_mae=d.abs_error.mean()))
    save("30_legacy",r)
    rev=[]
    for how,table in [("call",old),("unit",equal)]:
        for task,d in table.groupby("species"):
            a=d.set_index("model")
            x=a.loc["ExtraTrees",["file_f1","id_f1"]]-a.loc["Logistic",["file_f1","id_f1"]]
            rev.append(dict(task=task,weight=how,file_lead=x.file_f1,
                            strict_lead=x.id_f1,reversal=int(x.file_f1*x.id_f1<0)))
    save("19_legacy_reversals",rev)


def paired():
    d=pd.read_csv(T/"19_outer.csv")
    detail=pd.read_csv(T/"19_candidates.csv").query("selected==1")
    keys=["task","rep","policy"]
    groups=detail.groupby(keys)[["regret","shared_fraction"]].mean().reset_index()
    m=d.merge(groups,on=keys,validate="many_to_one")
    wide=m[m.policy!="excerpt"].pivot(index=["task","rep","weight"],columns="policy",
                                        values=["f1","brier","regret","shared_fraction"])
    wide.columns=[b+"_"+a for a,b in wide.columns]
    for metric in ("f1","brier","regret"):
        wide["delta_"+metric]=wide["strict_"+metric]-wide["file_"+metric]
    save("30_repeats",wide.reset_index())
    sums=wide.groupby(["task","weight"]).mean().reset_index()
    sums=sums.drop(columns=["strict_shared_fraction"])
    for how in ("unit","call"):
        q=sums[(sums.weight==how) & (sums.task.isin(SPECIES))]
        assert len(q)==7
        summary=dict(task="Seven species",weight=how,**q.mean(numeric_only=True).to_dict())
        sums=pd.concat([sums,pd.DataFrame([summary])],ignore_index=True)
    save("30_performance",sums)
    previous()


def fixed_reference():
    draws=pd.read_csv(T/"27_draws.csv").query('source=="cluster"')
    p=pd.read_csv(T/"19_predictions_animals.csv.gz").query("rep==0")
    rows=[]
    for task in [UK,"Goat"]:
        _,y,g,*_=data(task)
        sub=p.query("task==@task")
        for r in draws[draws.task==task].itertuples():
            freq=np.bincount(np.random.default_rng(270001+r.draw).integers(0,g.max()+1,g.max()+1),
                             minlength=g.max()+1)
            assert (freq>0).sum()==r.units
            row=dict(task=task,draw=r.draw,refit_ok=int(r.status=="ok"))
            if np.unique(y[freq[g]>0]).size==2:
                for name,a in sub.groupby("policy"):
                    f,b=scores(y,a[["p0","p1"]].to_numpy(),weights(g,freq),a.threshold.to_numpy())
                    row[name+"_f1"]=f
                    row[name+"_brier"]=b
                for metric in ("f1","brier"):
                    row["delta_"+metric]=row["strict_"+metric]-row["file_"+metric]
            if r.status=="ok":
                for metric in ("f1","brier"):
                    row["refit_"+metric]=getattr(r,"delta_"+metric)
            rows.append(row)
    f=pd.DataFrame(rows)
    save("27_fixed",f)
    summaries=[]
    for task,a in f.query("refit_ok==1").groupby("task"):
        for metric in ("f1","brier"):
            for est in ("refit","delta"):
                q=a[est+"_"+metric]
                vals=q.quantile([.025,.5,.975])
                # Mean MC standard error conditional on the realized set of viable draws.
                summaries.append(dict(task=task,metric=metric,method="frozen" if est=="delta" else est,
                    valid=len(q),mean=q.mean(),median=vals.iloc[1],lo=vals.iloc[0],
                    hi=vals.iloc[2],mcse_mean=q.std()/np.sqrt(len(q))))
    save("27_paired",summaries)


def conditional():
    """Paired fixed-prediction ranges. Never resample folds, repeats or calls."""
    pred=pd.concat([pd.read_csv(T/f"19_predictions_{tag}.csv.gz") for tag in
                    ["animals",*[f"it{j}" for j in range(REPS)]]],ignore_index=True)
    summary=[]
    draws=[]
    for t,task in enumerate(TASKS):
        rng=np.random.default_rng(300075+t)
        _,y,g,_,names,_,_=data(task)
        sub=pred[(pred.task==task)&(pred.policy!="excerpt")]
        c=len(names)
        n=g.max()+1
        counts=np.bincount(g)
        matrices=[]
        for policy in ("file","strict"):
            for j in range(REPS):
                a=sub[(sub.rep==j)&(sub.policy==policy)]
                p=a[[f"p{i}" for i in range(c)]].to_numpy()
                h=(p[:,1]>a.threshold.to_numpy()).astype(int) if c==2 else p.argmax(1)
                matrices.append(np.bincount(g*c*c+y*c+h,weights=1/counts[g],
                                             minlength=n*c*c).reshape(n,c*c))
        design=np.stack(matrices,axis=1).reshape(n,-1)
        values=[]
        failed=0
        while sum(map(len,values))<5000:
            num=min(500,5000-sum(map(len,values)))
            mult=rng.multinomial(n,[1/n]*n,size=num)
            cm=(mult@design).reshape(num,2,REPS,c,c)
            valid=(cm[:,0,0].sum(-1)>0).all(1)
            failed += int((~valid).sum())
            a=cm[valid]
            f=(2*np.diagonal(a,axis1=-2,axis2=-1)/(a.sum(-2)+a.sum(-1))).mean(axis=(2,3))
            values.append(f[:,1]-f[:,0])
        delta=np.concatenate(values)
        if task in SPECIES:
            draws.append(delta)
        summary.append(dict(task=task,discarded=failed,valid=len(delta),values=delta))
    summary.append(dict(task="Seven species",discarded=0,valid=5000))
    all_draws=np.stack(draws)
    means=all_draws.mean(axis=0)
    ref=pd.read_csv(T/"30_performance.csv").query("weight=='unit'").set_index("task")
    for row in summary:
        delta=row.pop("values") if row["task"]!="Seven species" else means
        row["delta_f1"]=ref.loc[row["task"],"delta_f1"]
        row["lo"],row["median"],row["hi"]=np.quantile(delta,[.025,.5,.975])
        row["mcse_mean"]=delta.std(ddof=1)/np.sqrt(len(delta))
    save("30_conditional",summary)
    val=ref.loc[SPECIES,"delta_f1"]
    save("30_omission",[dict(omitted=task,delta_f1=val.drop(task).mean()) for task in SPECIES])



def support():
    """Reconstruct all absent labels before any model is fit in a cluster draw."""
    draws=pd.read_csv(T/"27_draws.csv").query('source=="cluster"')
    rows=[]
    for r in draws.itertuples():
        task=r.task
        _,y,g,_,names,groups,_=data(task)
        outer,masks=partition(task,SPLIT)
        freq=np.bincount(np.random.default_rng(270001+r.draw).integers(0,len(groups),len(groups)),
                         minlength=len(groups))
        missing=[]
        max_count_gap=0
        for f,design in enumerate(masks):
            train=(outer!=f)
            if not freq[g[~train]].sum():
                continue
            totals={}
            for name,fold in design.items():
                totals[name]=[]
                for k in range(3):
                    a=np.bincount(y[train][fold!=k],weights=freq[g[train][fold!=k]],minlength=len(names))
                    totals[name].append(a)
                    if freq[g[train][fold==k]].sum()>0 and a.min()==0:
                        for idx in np.flatnonzero(a==0):
                            missing.append(f"{name}.{f}.{k}.{names[idx]}")
            max_count_gap=max(max_count_gap,np.max(abs(np.array(totals["file"])-np.array(totals["strict"]))))
        assert (len(missing)>0)==(r.status in {"missing_training_class","insufficient_inner_folds"})
        rows.append(dict(task=task,draw=r.draw,copies_99030=freq[groups==99030][0],
            n_missing=len(missing),missing_in="|".join(missing),max_train_count_gap=max_count_gap))
    save("27_support",rows)
    combined=draws.merge(pd.DataFrame(rows),on=["task","draw"],validate="one_to_one")
    combined["present"]=(combined.copies_99030>0).astype(int)
    groups=[]
    for (task,present),sub in combined.groupby(["task","present"]):
        ok=sub[sub.status=="ok"]
        groups.append(dict(task=task,present=present,attempts=len(sub),valid=len(ok),
             failures=len(sub)-len(ok),mean_f1_delta=ok.delta_f1.mean(),
             median_f1_delta=ok.delta_f1.median(),mean_brier_delta=ok.delta_brier.mean()))
    save("27_presence",groups)



def verify():
    from sklearn.metrics import f1_score
    assert __debug__, "Enable numerical assertions"
    cand=pd.read_csv(T/"19_candidates.csv")
    records=pd.read_csv(T/"19_outer.csv").set_index(["task","rep","policy","weight"])
    assert len(cand)==(len(TASKS)*2+1)*REPS*4*len(MODELS)
    assert cand.loc[cand.policy=="strict","shared_fraction"].max()==0
    for _, sub in cand.groupby(["task","rep","fold","policy"]):
        take=sub[sub.selected==1]
        assert len(take)==1 and np.isclose(take.inner_f1.iloc[0],sub.inner_f1.max())
        assert np.allclose(sub.regret,sub.outer_f1.max()-sub.outer_f1)
    checked=0
    for tag in ["animals",*[f"it{j}" for j in range(REPS)]]:
        pred=pd.read_csv(T/f"19_predictions_{tag}.csv.gz")
        for (task,j,name),d in pred.groupby(["task","rep","policy"]):
            _,y,g,_,names,_,_ = data(task)
            outer,masks=partition(task,SPLIT+j)
            assert np.array_equal(d.fold,outer)
            assert np.array_equal(d.row,np.arange(len(y))) and np.array_equal(d.unit,g)
            assert np.array_equal(d.y,y)
            c=len(names)
            p=d[[f"p{i}" for i in range(c)]].to_numpy()
            assert np.allclose(p.sum(axis=1),1) and (p>=0).all() and (p<=1).all()
            h=(p[:,1]>d.threshold.to_numpy()).astype(int) if c==2 else p.argmax(1)
            b=1-2*p[np.arange(len(y)),y]+(p**2).sum(1)
            assert d.groupby("unit").fold.nunique().max()==1
            unit=1/np.bincount(g)[g]
            for how,wt in [("unit",unit),("call",np.ones(len(y)))]:
                r=records.loc[(task,j,name,how)]
                assert np.isclose(f1_score(y,h,average="macro",sample_weight=wt),r.f1,atol=2e-9), (task,j,name,r.f1)
                assert np.isclose(np.average(b,weights=wt),r.brier)
                checked+=1
    assert checked==len(records)
    v=pd.read_csv(T/"27_draws.csv")
    assert len(v)==2*(BOOT+2*STRESS)
    for (task,kind),d in v.groupby(["task","source"]):
        ok=d[d.status=="ok"]
        z=ok.iloc[0]
        r=refit((task,kind,int(z.draw)))
        for k in ("f1","brier"):
            assert np.allclose(ok["delta_"+k],ok["strict_"+k]-ok["file_"+k])
            assert np.isclose(r["delta_"+k],z["delta_"+k])
    support_rows=pd.read_csv(T/"27_support.csv")
    assert len(support_rows)==2*BOOT
    assert support_rows.n_missing.gt(0).sum()==v.status.isin(["missing_training_class","insufficient_inner_folds"]).sum()
    fixed=pd.read_csv(T/"27_fixed.csv")
    assert len(fixed)==BOOT*2
    for r in pd.read_csv(T/"27_paired.csv").itertuples():
        sub=fixed[(fixed.task==r.task) & (fixed.refit_ok==1)]
        key=("delta_" if r.method=="frozen" else "refit_")+r.metric
        assert len(sub)==r.valid
        assert np.allclose(sub[key].quantile([.025,.5,.975]),[r.lo,r.median,r.hi])
    p=pd.read_csv(T/"30_performance.csv")
    for r in p.itertuples():
        q=records.reset_index()
        tasks=SPECIES if r.task=="Seven species" else [r.task]
        q=q[q.task.isin(tasks)&(q.weight==r.weight)].groupby("policy")[["f1","brier"]].mean()
        assert np.allclose(q.loc["strict"]-q.loc["file"],[r.delta_f1,r.delta_brier])
    q=pd.read_csv(T/"30_conditional.csv")
    assert np.allclose(q.delta_f1, p.query("weight=='unit'").set_index("task").loc[q.task,"delta_f1"])
    assert (q.valid==5000).all()
    print("A19/A27/A30 verified",checked,"pooled scores,",len(v),"attempts and 6 selected full refits.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Verify archived tables and rerun six draws")
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--archive",type=Path,help="Run the paired protocol on an additional measured CSV")
    args=parser.parse_args()
    if args.archive:
        if args.check or not __debug__:
            raise ValueError("Run external evaluation separately with assertions enabled")
        EXTERNAL_PATH=args.archive
        external=[]
        for rep in range(REPS):
            external.extend(one_trial((EXTERNAL,rep))[0])
        print(pd.DataFrame(external).to_csv(index=False),end="")
        raise SystemExit
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    if not args.check:
        T.mkdir(exist_ok=True,parents=True)
        nested(args.jobs)
        refits(args.jobs)
        fixed_reference()
        paired()
        support()
        conditional()
    verify()
