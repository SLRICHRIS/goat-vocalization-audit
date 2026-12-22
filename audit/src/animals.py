"""Rebuild the paired animal analyses for audit phases 21, 24 and 29.
Run from the repository root. Inputs are released measurements only.
"""
import os
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, ndtr

OUT = Path("audit/tables")
FEATURES = ["active_s", "amp_iqr_db", "amp_change_db", "zcr", "centroid_hz",
            "rolloff85_hz", "entropy", "flatness", *[f"mfcc{i:02d}" for i in range(1, 7)]]
FAMILIES = {"Cow/cattle": "Bovidae", "Goat": "Bovidae", "Sheep": "Bovidae",
            "Horse": "Equidae", "Przewalski's horse": "Equidae",
            "Pig": "Suidae", "Wild boar": "Suidae"}
WILD = {"Przewalski's horse", "Wild boar"}
UK = "UK contexts"
REPS21, REPS24 = 40, 24


def save(data, name):
    frame = pd.DataFrame(data)
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    return frame


def load():
    meta = pd.read_csv("results/Ungulate_manifest.csv")
    a = pd.read_csv("extension/tables/species_features.csv")
    assert len(a) == len(meta) == 3181 and a.file.is_unique
    m = a.loc[a.kept].merge(meta, on=["file", "animal_id", "species", "valence"],
                            validate="one_to_one")
    assert len(m) == 2592 and m.sha256.is_unique and set(m.species) == set(FAMILIES)
    assert set(m.valence) == {"Negative", "Positive"}
    m["y"] = (m.valence == "Positive").astype(int)
    m["task"] = m.species
    u = pd.read_csv("results/UK_calls.csv")
    bad = pd.read_csv("results/UK_near_duplicates.csv").query("contained_flag == 1")
    u = u[~u.file.isin(set(bad.file_a) | set(bad.file_b))]
    assert len(u) == 357 and set(u.file) == set(m[m.species == "Goat"].file)
    u = u[u.context.isin(["FoodFrustration", "ShortIsolation"])].copy()
    assert len(u) == 264
    u["y"] = (u.context == "ShortIsolation").astype(int)
    u["task"] = UK
    cols = ["task", "file", "animal_id", "y"] + FEATURES
    all_rows = pd.concat([m[cols], u[cols]], ignore_index=True)
    assert np.isfinite(all_rows[FEATURES]).all().all()
    counts = all_rows.groupby(["task", "animal_id", "y"]).size().unstack(fill_value=0)
    counts.columns = ["n0", "n1"]
    counts["minimum"] = counts.min(axis=1)
    counts = counts.reset_index()
    s = counts[counts.task != UK]
    assert (len(s), sum(s.minimum >= 1), sum(s.minimum >= 2)) == (167, 104, 90)
    pair = all_rows.groupby(["task", "animal_id"]).y.transform("nunique") == 2
    d = all_rows[pair].reset_index(drop=True)
    assert len(d[d.task == UK]) == 232 and len(d[d.task != UK]) == 2147
    return d, counts


def predict(x, y, tr, te, weight=None):
    """Weighted mean logistic loss plus ||beta||^2/200. No intercept penalty.
    Solve the small convex problem by damped Newton, checked against sklearn.
    """
    a, b = x[tr], y[tr]
    w = np.ones(len(tr)) if weight is None else np.asarray(weight, dtype=float)
    w = w / w.sum()
    mu = w @ a
    sd = np.sqrt(w @ ((a-mu)**2))
    sd[sd < 1e-12] = 1.0
    z = np.column_stack(((a-mu)/sd, np.ones(len(tr))))
    beta = np.zeros(z.shape[1])
    reg = np.full(len(beta), .01)
    reg[-1] = 0
    for _ in range(60):
        v = z @ beta
        prob = expit(v)
        grad = z.T @ (w * (prob-b)) + reg * beta
        if np.max(np.abs(grad)) < 2e-9:
            break
        hess = (z.T * (w * prob * (1-prob))) @ z + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        # Backtrack only for large steps. Tiny steps can suffer round-off in loss.
        if np.max(np.abs(step)) > .1:
            loss = w @ (np.logaddexp(0, v)-b*v) + .5 * reg @ (beta**2)
            while True:
                trial = beta - step
                v = z @ trial
                if w @ (np.logaddexp(0, v)-b*v) + .5 * reg @ (trial**2) <= loss + 1e-14:
                    break
                step *= .5
        beta -= step
    else:
        raise RuntimeError("Unconverged weighted logistic model")
    return expit((x[te]-mu)/sd @ beta[:-1] + beta[-1])


def groups(frame):
    return {int(g): (np.flatnonzero((frame.animal_id.to_numpy() == g) & (frame.y.to_numpy() == 0)),
                     np.flatnonzero((frame.animal_id.to_numpy() == g) & (frame.y.to_numpy() == 1)))
            for g in sorted(frame.animal_id.unique())}


def trial21(frame, task, rng):
    x, y = frame[FEATURES].to_numpy(), frame.y.to_numpy()
    cells = groups(frame)
    feasible = [g for g, c in cells.items() if min(map(len, c)) >= 2]
    assert len(feasible) >= 2
    rows = []
    for query in feasible:
        donors = [g for g in feasible if g != query]
        for rep in range(REPS21):
            donor = int(rng.choice(donors))
            # Remove a random call per class from each of the two candidate animals.
            # The query pair is the common test. Donor holdbacks ensure symmetry.
            left, right = [[rng.permutation(v) for v in cells[g]] for g in (query, donor)]
            test = np.array([c[0] for c in left])
            lim = [min(len(a),len(b))-1 for a,b in zip(left, right)]
            background = [cells[g] for g in cells if g not in (query, donor)]
            row = dict(task=task, animal=query, donor=donor, rep=rep,
                       negative=frame.file.iat[test[0]], positive=frame.file.iat[test[1]],
                       n0=lim[0], n1=lim[1])
            for arm, candidate in [("familiar", left), ("unseen", right)]:
                parts = background + [[c[1:n+1] for c,n in zip(candidate, lim)]]
                train = np.concatenate([c for pair in parts for c in pair])
                assert not np.isin(train, test).any() and y[test].tolist() == [0,1]
                assert (query in frame.animal_id.to_numpy()[train]) == (arm == "familiar")
                if arm == "familiar":
                    sizes = np.bincount(y[train])
                else:
                    assert (np.bincount(y[train]) == sizes).all()
                cell_n = np.array([[len(c) for c in pair] for pair in parts])
                pool_n = cell_n.copy()
                pool_n[-1] = [len(c)-1 for c in candidate]
                for rule in ["empirical", "balanced"]:
                    fraction = pool_n / pool_n.sum(axis=1, keepdims=True) if rule == "empirical" else .5
                    w = np.repeat((fraction / cell_n).ravel(), cell_n.ravel())
                    assert np.isclose(w.sum(),len(parts))
                    p = predict(x, y, train, test, w)
                    row[f"{arm}_{rule}_brier"] = (p[0]**2 + (1-p[1])**2)/2
                    row[f"{arm}_{rule}_ba"] = .5*int(p[0] <= .5) + .5*int(p[1] > .5)
            rows.append(row)
    return rows


def phase21(d, counts):
    rng = np.random.default_rng(210421)
    save(counts, "21_support")
    rows = []
    for task, frame in d.groupby("task"):
        rows.extend(trial21(frame, task, rng))
    trials = pd.DataFrame(rows)
    metrics = list(trials.columns[8:])
    for rule in ("empirical", "balanced"):
        trials[rule+"_gain"] = trials["unseen_"+rule+"_brier"] - trials["familiar_"+rule+"_brier"]
        metrics.append(rule+"_gain")
    trials["interaction"] = trials.empirical_gain - trials.balanced_gain
    metrics.append("interaction")
    trials.to_csv(OUT / "21_trials.csv.gz", index=False, float_format="%.12g",
                  compression={"method":"gzip", "mtime":0})
    animal = trials.groupby(["task", "animal"])[metrics].mean().reset_index()
    save(animal, "21_animals")
    summary = animal.groupby("task")[metrics].mean()
    summary["animals"] = animal.groupby("task").size()
    summary["draws_per_animal"] = REPS21
    for c in ["empirical_gain", "balanced_gain", "interaction"]:
        # Spread across callers using their averages. No independence claim.
        for q in [.25, .5, .75]:
            summary[f"{c}_q{int(100*q)}"] = animal.groupby("task")[c].quantile(q)
        rep_mean = trials.groupby(["task", "rep"])[c].mean()
        summary[c+"_mcse"] = rep_mean.groupby(level=0).std()/np.sqrt(REPS21)
    save(summary.reset_index(), "21_familiarity")


def scores(y, p):
    pos, neg = p[y == 1], p[y == 0]
    ordering = pos[:,None]-neg
    return np.array([.5*((pos > .5).mean()+(neg <= .5).mean()),
                     ((ordering > 0)+.5*(ordering == 0)).mean(),
                     .5*((neg**2).mean()+((1-pos)**2).mean())])


def phase24(d):
    rng = np.random.default_rng(240424)
    rows, support, draws = [], [], []
    for task, frame in d.groupby("task"):
        x, y = frame[FEATURES].to_numpy(), frame.y.to_numpy()
        cells = groups(frame)
        for base in [1,2,3,4,6,8]:
            for k in [1,2,3,4]:
                pool = [g for g,c in cells.items() if min(map(len,c)) >= 2*k]
                ok = len(pool) >= 2*base+1
                info = dict(task=task, calls=4*base*k, depth_ids=base, breadth_ids=2*base,
                            depth_per_label=2*k, breadth_per_label=k, available=len(pool))
                support.append(dict(**info, supported=ok))
                if not ok:
                    continue
                for query in cells:
                    test = np.concatenate(cells[query])
                    donors = np.array([g for g in pool if g != query])
                    measurements = []
                    for _ in range(REPS24):
                        sampled = rng.choice(donors, size=2*base, replace=False)
                        chosen = np.array([[rng.choice(c, size=2*k, replace=False)
                                            for c in cells[g]] for g in sampled])
                        train = [chosen[:base].ravel(), chosen[:, :, :k].ravel()]
                        both = []
                        for tr in train:
                            assert np.all(np.bincount(y[tr]) == 2*k*base)
                            assert not np.isin(test, tr).any()
                            both.extend(scores(y[test], predict(x,y,tr,test)))
                        measurements.append(both)
                        draws.append([task,base,k,query,len(measurements),*both])
                    obs = np.array(measurements)
                    a = dict(**info, animal=query, draws=REPS24)
                    for j,m in enumerate(("ba", "auc", "brier")):
                        a["depth_"+m] = obs[:,j].mean()
                        a["breadth_"+m] = obs[:,j+3].mean()
                        diff = obs[:,j+3] - obs[:,j]
                        a["difference_"+m] = diff.mean()
                        a["mc_var_"+m] = diff.var(ddof=1)/REPS24
                    rows.append(a)
    pd.DataFrame(draws, columns=["task","depth_ids","breadth_per_label","animal","rep",
        "depth_ba","depth_auc","depth_brier","breadth_ba","breadth_auc","breadth_brier"]).to_csv(
        OUT / "24_trials.csv.gz",index=False,float_format="%.12g",
        compression={"method":"gzip", "mtime":0})
    save(support, "24_support")
    frame = save(rows, "24_heldout")
    key = list(info.keys())
    grouped = frame.groupby(key)
    summary = grouped[[c for c in frame if c.endswith(("_ba","_auc","_brier"))]].mean()
    summary["test_animals"] = grouped.size()
    for metric in ("ba", "auc", "brier"):
        summary["mcse_"+metric] = np.sqrt(summary.pop("mc_var_"+metric)/summary.test_animals)
    save(summary.reset_index(), "24_budget")


def hierarchy(delta, se, tau_sd, mu_sd=.20, step=.0005):
    """Normal random effects. Integrate tau by midpoint quadrature, mu analytically."""
    tau = np.arange(step/2, 2., step)
    prec = 1/(se[:,None]**2 + tau**2)
    v = 1/(1/mu_sd**2 + prec.sum(axis=0))
    mean = v * (delta @ prec)
    logpost = .5*(np.log(prec).sum(axis=0) + np.log(v)
                  - (delta**2 @ prec) + mean**2/v - (tau/tau_sd)**2)
    mass = np.exp(logpost-logpost.max())
    mass /= mass.sum()

    def quantile(p, predictive=False):
        spread = np.sqrt(v + tau**2) if predictive else np.sqrt(v)
        return brentq(lambda z: mass @ ndtr((z-mean)/spread)-p, -5, 5)

    return dict(mean=mass@mean, low=quantile(.025), high=quantile(.975),
                pred_low=quantile(.025, True), pred_high=quantile(.975, True),
                tau_mean=mass @ tau)


def phase29(d):
    frame = d[d.task != UK].reset_index(drop=True).copy()
    x, y = frame[FEATURES].to_numpy(), frame.y.to_numpy()
    frame["mass"] = (1/frame.groupby("task").animal_id.transform("nunique")
                     /frame.groupby(["task","animal_id","y"]).file.transform("size")/2)
    assert np.allclose(frame.groupby("task").mass.sum(), 1)
    rows, details, preds = [], [], []
    for task in sorted(FAMILIES):
        test = np.flatnonzero(frame.task == task)
        ids = frame.animal_id.to_numpy()[test]
        others = set(FAMILIES) - {task}
        family = {k for k in others if FAMILIES[k] != FAMILIES[task]}
        controls = [set(x) for x in combinations(sorted(others),len(family)) if set(x) != family]
        conditions = dict(species=others, family=family,
                          opposite={k for k in others if (task in WILD) != (k in WILD)})
        if task != "Goat":
            conditions.update(species_without_goat=others-{"Goat"},
                              family_without_goat=family-{"Goat"})
        for j,selection in enumerate(controls):
            conditions[f"matched_{j:02d}"] = selection
        for case, selection in conditions.items():
            train = np.flatnonzero(frame.task.isin(selection))
            assert task not in selection and len(train) > 0
            assert not np.isin(train, test).any()
            prob = predict(x, y, train, test, frame.mass.to_numpy()[train])
            if not case.startswith("matched"):
                for i,p in zip(test,prob):
                    preds.append([task,case,frame.file.iat[i],frame.animal_id.iat[i],y[i],p])
            details.append(dict(task=task, case=case, train_species="|".join(sorted(selection)),
                                species_count=len(selection), train_calls=len(train),
                                train_animals=frame.iloc[train].groupby("task").animal_id.nunique().sum(),
                                test_animals=len(set(ids)),test_calls=len(test)))
            for caller in sorted(set(ids)):
                mask = ids == caller
                ba,auc,brier = scores(y[test][mask],prob[mask])
                rows.append(dict(task=task, animal=caller, case=case, ba=ba, auc=auc, brier=brier))
    pd.DataFrame(preds,columns=["task","case","file","animal","y","positive_probability"]).to_csv(
        OUT / "29_predictions.csv.gz", index=False,float_format="%.15g",
        compression={"method":"gzip", "mtime":0})
    save(details,"29_training")
    by_id = save(rows,"29_heldout")
    by_id.loc[by_id.case.str.startswith("matched"),"case"] = "matched"
    all_cases = by_id.groupby(["task","animal","case"]).auc.mean().unstack()
    all_cases["change"] = all_cases.family-all_cases.species
    all_cases["vs_matched"] = all_cases.family-all_cases.matched
    summary = all_cases.groupby("task").mean().add_suffix("_auc")
    summary["n_animals"] = all_cases.groupby("task").size()
    summary["family"] = [FAMILIES[s] for s in summary.index]
    summary["type"] = ["wild" if s in WILD else "domestic" for s in summary.index]
    for c in ("change","vs_matched"):
        summary[c+"_se"] = all_cases.groupby("task")[c].sem()
    summary.index.name = "task"
    save(summary.reset_index(),"29_transfer")
    strata = []
    for name, block, suff in [("All",summary,""), ("Domestic",summary[summary.type=="domestic"],""),
                               ("Wild",summary[summary.type=="wild"],""),
                               ("Exclude goat targets",summary.drop("Goat"),""),
                               ("Remove goat completely",summary.drop("Goat"),"_without_goat")]:
        loso, lofo = block["species"+suff+"_auc"].mean(), block["family"+suff+"_auc"].mean()
        strata.append(dict(partition=name, n_species=len(block), n_animals=block.n_animals.sum(),
                           species_auc=loso,family_auc=lofo,change=lofo-loso))
    save(strata,"29_strata")
    sensitivity = []
    for effect in ("change","vs_matched"):
        for scale, factor, mu_sd, drop in ([(q,1,.2,None) for q in (.02,.05,.15)]
                + [(.05,2,.2,None),(.05,1,.4,None)]
                + [(.05,1,.2,k) for k in summary.index]):
            block = summary if drop is None else summary.drop(drop)
            args = (block[effect+"_auc"].to_numpy(), block[effect+"_se"].to_numpy()*factor,
                    scale, mu_sd)
            res = hierarchy(*args)
            check = hierarchy(*args, step=.00025)
            error = max(abs(res[k]-check[k]) for k in res)
            sensitivity.append(dict(effect=effect, tau_sd=scale, mu_sd=mu_sd, se_scale=factor,
                                    omit_target=drop or "None", **res, max_quadrature_diff=error))
    save(sensitivity,"29_hierarchy")



def scoring_ranges():
    """Delete scoring units, never the corresponding training records or fits."""
    a = pd.read_csv(OUT / "21_animals.csv")
    b = pd.read_csv(OUT / "24_heldout.csv")
    for phase, arms, metrics in [
            ("21", a, ["empirical_gain", "balanced_gain", "interaction"]),
            ("24", b[b.calls == 4], ["difference_ba", "difference_auc", "difference_brier"])]:
        rows = []
        for metric in metrics:
            for task, block in arms.groupby("task"):
                v = block[metric].to_numpy()
                drop = (v.sum()-v)/(len(v)-1)
                rows.append(dict(task=task, metric=metric, unit="animal", n=len(v),
                                 mean=v.mean(), minimum=drop.min(), maximum=drop.max(),
                                 omit_for_min=int(block.animal.iloc[drop.argmin()]),
                                 omit_for_max=int(block.animal.iloc[drop.argmax()])))
            species = arms[arms.task != UK].groupby("task")[metric].mean()
            drop = (species.sum()-species)/(len(species)-1)
            rows.append(dict(task="Valence", metric=metric, unit="species", n=len(species),
                             mean=species.mean(), minimum=drop.min(), maximum=drop.max(),
                             omit_for_min=drop.idxmin(), omit_for_max=drop.idxmax()))
        save(rows,phase+"_scoring")


def verify():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    def read(name):
        return pd.read_csv(OUT / (name + ("" if name.endswith(".gz") else ".csv")),
                           keep_default_na=False)

    d, counts = load()
    assert read("21_support").equals(counts)
    # Independent optimizer and scaling check using a real caller holdout from each task.
    for task, frame in d.groupby("task"):
        x, y = frame[FEATURES].to_numpy(), frame.y.to_numpy()
        groups_ = frame.animal_id.to_numpy()
        tr, te = np.flatnonzero(groups_ != groups_[0]), np.flatnonzero(groups_ == groups_[0])
        w = 1/frame.groupby(["animal_id", "y"]).file.transform("size").to_numpy()[tr]
        w = 100*w/w.sum()
        norm = StandardScaler().fit(x[tr], sample_weight=w)
        other = LogisticRegression(C=1,tol=1e-10,max_iter=500)
        other.fit(norm.transform(x[tr]),y[tr],sample_weight=w)
        p = other.predict_proba(norm.transform(x[te]))[:,1]
        assert np.max(abs(p-predict(x,y,tr,te,w))) < 1e-6

    a = read("21_trials.csv.gz")
    assert len(a) == 96 * REPS21 and a.groupby(["task","animal"]).size().eq(REPS21).all()
    assert (a.donor != a.animal).all()
    check = a.merge(counts,left_on=["task","animal"],right_on=["task","animal_id"],
                    suffixes=["", "_query"],validate="many_to_one").merge(
                    counts,left_on=["task","donor"],right_on=["task","animal_id"],
                    suffixes=["", "_donor"],validate="many_to_one")
    for tag, y in (("negative",0),("positive",1)):
        actual = a.merge(d[["task","file","y","animal_id"]],left_on=["task",tag],
                         right_on=["task","file"],validate="many_to_one")
        assert len(actual) == len(a) and (actual.y == y).all() and (actual.animal_id == actual.animal).all()
        n = f"n{y}"
        assert (check[n] == np.minimum(check[n+"_query"],check[n+"_donor"])-1).all()
    for rule in ["empirical","balanced"]:
        assert np.allclose(a[rule+"_gain"],a["unseen_"+rule+"_brier"]-a["familiar_"+rule+"_brier"])
    assert np.allclose(a.interaction,a.empirical_gain-a.balanced_gain)
    sa = read("21_familiarity").set_index("task")
    aa = read("21_animals").set_index(["task","animal"])
    assert np.allclose(aa,a.groupby(["task","animal"])[aa.columns].mean())
    assert np.allclose(sa[aa.columns],aa.groupby("task").mean())

    b = read("24_trials.csv.gz")
    k = ["task","depth_ids","breadth_per_label","animal"]
    b1 = read("24_heldout").set_index(k).sort_index()
    assert b.groupby(k).size().eq(REPS24).all()
    sb = read("24_budget").set_index(k[:-1]).sort_index()
    available = read("24_support")
    assert len(available) == 192 and len(sb) == available.supported.sum()
    for row in available.itertuples():
        support = counts[(counts.task==row.task) & (counts.minimum>=row.depth_per_label)]
        assert row.available == len(support)
        assert row.supported == (row.available > row.breadth_ids)
        assert row.calls == 2*row.breadth_ids*row.breadth_per_label == 2*row.depth_ids*row.depth_per_label
    assert (sb.test_animals == b1.groupby(k[:-1]).size()).all()
    for score in ("ba","auc","brier"):
        diff = b["breadth_"+score]-b["depth_"+score]
        assert np.allclose(diff.groupby([b[tag] for tag in k]).mean(),b1["difference_"+score])
        assert np.allclose(b1["difference_"+score].groupby(k[:-1]).mean(),sb["difference_"+score])

    c = read("29_predictions.csv.gz")
    released = read("29_heldout")
    plans = read("29_training")
    for row in plans.itertuples():
        train = row.train_species.split("|")
        assert row.task not in train and len(train)==row.species_count
        if row.case.startswith("family"):
            assert all(FAMILIES[s]!=FAMILIES[row.task] for s in train)
        if row.case.endswith("without_goat"):
            assert "Goat" not in train
    mapping = released.set_index(["task","case","animal"]).auc
    for idx, grp in c.groupby(["task","case","animal"]):
        assert np.isclose(mapping.loc[idx], roc_auc_score(grp.y,grp.positive_probability))
    sc = read("29_transfer").set_index("task")
    for case in ("species","family","opposite","matched"):
        take = released.case.str.startswith("matched_") if case=="matched" else released.case.eq(case)
        assert np.allclose(sc[case+"_auc"],released[take].groupby("task").auc.mean())
    assert np.allclose(sc.family_auc-sc.species_auc, sc.change_auc)
    assert sc.n_animals.sum() == 104 and read("29_hierarchy").max_quadrature_diff.max()<1e-5
    for phase, table in [("21",aa.reset_index()),("24",b1.reset_index().query("calls == 4"))]:
        for r in read(phase+"_scoring").itertuples():
            if r.unit == "animal":
                v = table[table.task == r.task][r.metric]
            else:
                v = table[table.task != UK].groupby("task")[r.metric].mean()
            leaving_out = [v.drop(i).mean() for i in v.index]
            assert np.allclose([r.minimum, r.maximum], [min(leaving_out),max(leaving_out)])
    print(f"A21 / A24 / A29 passed: {len(a)} swaps, {len(b)} budget pairs, "
          f"{len(plans)} transfer fits, {len(c)} primary and sensitivity scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the committed tables only.")
    if not parser.parse_args().check:
        OUT.mkdir(parents=True, exist_ok=True)
        data, coverage = load()
        phase21(data, coverage)
        phase24(data)
        phase29(data)
        scoring_ranges()
    verify()
