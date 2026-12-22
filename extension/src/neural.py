"""Fixed neural baselines. Each seed and fold starts with a new head or network."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from bench import scored
from design import T, designs, labels, source
from torch import nn


class Residual(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(a, b, 3, stride, 1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, 1, 1, bias=False),
            nn.BatchNorm2d(b),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))
            if a != b
            else nn.Identity()
        )

    def forward(self, x):
        return torch.relu(self.skip(x) + self.main(x))


def net(name, k):
    if name == "ResNet18":
        # 1 stem convolution + 8 two-convolution residual blocks + classifier.
        layers = [
            nn.Conv2d(1, 8, 5, 2, 2, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
        ]
        w = 8
        for width in [8, 16, 32, 64]:
            layers.extend([Residual(w, width, 1 if width == 8 else 2), Residual(width, width, 1)])
            w = width
        return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(w, k))
    if name == "WaveCNN":
        return nn.Sequential(
            nn.Conv1d(1, 16, 64, stride=16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 9, stride=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, k),
        )
    return nn.Linear(1024, k)


def infer(m, x):
    with torch.no_grad():
        return torch.cat([m(batch).softmax(1) for batch in x.split(128)]).numpy()


def train(x, y, tr, te, name, seed):
    torch.manual_seed(seed)
    m = net(name, len(np.unique(y)))
    avg = 0 if name == "YAMNet" else None
    mu = x[tr].mean(dim=avg)
    sd = x[tr].std(dim=avg)
    x = (x - mu) / sd.clamp_min(1e-5)
    if name == "YAMNet":
        x[:, sd <= 1e-5] = 0
    yt = torch.tensor(y, dtype=torch.long)
    count = yt[tr].bincount(minlength=len(np.unique(y)))
    assert (count > 0).all()
    loss = nn.CrossEntropyLoss(weight=1 / count.float())
    opt = torch.optim.AdamW(
        m.parameters(), lr=0.003 if name != "YAMNet" else 0.001, weight_decay=0.01
    )
    epochs = 8 if name == "YAMNet" else 5
    m.train()
    for _ in range(epochs):
        for ids in torch.as_tensor(tr)[torch.randperm(len(tr))].split(96):
            if len(ids) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            l = loss(m(x[ids]), yt[ids])
            l.backward()
            opt.step()
    m.eval()
    return m, x[te], infer(m, x[te])


def occlude(m, v, y, p):
    # Perturb activations at the input of the spectrogram network only. Never generate new training rows.
    ref = p[np.arange(len(y)), y]
    rows = []
    for a, k in [(2, 4), (3, 4)]:
        for j, ix in enumerate(np.array_split(np.arange(v.shape[a]), k)):
            q = v.clone()
            if a == 2:
                q[:, :, ix, :] = 0
            else:
                q[:, :, :, ix] = 0
            diff = ref - infer(m, q)[np.arange(len(y)), y]
            rows.append(
                dict(
                    axis="time" if a == 2 else "mel",
                    segment=j + 1,
                    first=ix[0],
                    last=ix[-1],
                    mean_probability_loss=diff.mean(),
                    n=len(y),
                )
            )
    return rows


def run(country, name, cache):
    d = source(country)
    z = np.load(cache / (country + ".npz"))
    assert np.array_equal(z["files"], d.file)
    idx = {"YAMNet": "emb", "ResNet18": "spec", "WaveCNN": "raw"}[name]
    x = torch.from_numpy(z[idx])
    if name != "YAMNet":
        x = x[:, None]
    y = labels(d)
    res = []
    o = []
    start = time.time()
    for protocol, folds in designs(d, country):
        if protocol not in ("supplied", "linked", "caller", "random"):
            continue
        for seed in [42, 137]:
            for fold in np.unique(folds[folds >= 0]):
                tr, te = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                m, v, p = train(x, y, tr, te, name, seed)
                res.append(scored(te, y, p, "context", protocol, fold, seed))
                # Derived binary score from multiclass probabilities. No binary refit.
                keep = np.ones(len(te), bool) if country == "IT" else y[te] != 0
                if country == "IT":
                    a = p[:, -1]
                else:
                    with torch.no_grad():
                        a = torch.cat(
                            [m(batch)[:, 1:].softmax(1)[:, 1] for batch in v.split(128)]
                        ).numpy()
                res.append(
                    scored(
                        te[keep],
                        labels(d, True),
                        np.c_[1 - a, a][keep],
                        "isolation",
                        protocol,
                        fold,
                        seed,
                    )
                )
                if name == "ResNet18" and seed == 42 and protocol in ("linked", "caller"):
                    for row in occlude(m, v, y[te], p):
                        o.append(dict(country=country, fold=fold, **row))
            print(country, name, protocol, seed, round(time.time() - start, 1), flush=True)
    if o:
        pd.DataFrame(o).to_csv(T / f"{country}_occlusion.csv", index=False)
    pd.concat(res).to_csv(
        T / f"{country}_neural_{name}.csv.gz",
        index=False,
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/derived"))
    ap.add_argument("--model", default="all")
    ap.add_argument("--country", default="all")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in ["WaveCNN", "ResNet18", "YAMNet"] if args.model == "all" else [args.model]:
        for c in ["UK", "IT"] if args.country == "all" else [args.country]:
            run(c, name, args.cache)
