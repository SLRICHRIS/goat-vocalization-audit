"""Fast path for exactly the binary, finite, bootstrap=False A19 model menu.

Use scikit-learn 1.8.0's own compiled Gini and splitter classes. The tests
compare the resulting probabilities with the public estimator implementation.
"""

from functools import lru_cache

import numpy as np
import selection as original
from sklearn.linear_model import LogisticRegression
from sklearn.tree import _criterion, _splitter, _tree

reference = original.probabilities
NCLASS = np.array([2], dtype=np.intp)
MAXINT = np.iinfo(np.int32).max


@lru_cache(maxsize=4096)
def seeds(seed):
    # RandomState in each tree draws one initial state for the C splitter.
    forest = np.random.RandomState(seed)
    return tuple(
        int(np.random.RandomState(j).randint(0, MAXINT))
        for j in forest.randint(MAXINT, size=16)
    )


class InitialState:
    def __init__(self, value):
        self.value = value

    def randint(self, lo, hi):
        assert lo == 0 and hi == MAXINT
        return self.value


def forest(a, b, y, w, seed, random):
    X = np.asarray(a, dtype=np.float32)
    Y = np.ascontiguousarray(y.reshape(-1, 1), dtype=np.float64)
    W = np.ascontiguousarray(w, dtype=np.float64)
    test = np.asarray(b, dtype=np.float32)
    p = np.zeros((len(test), 2))
    typ = _splitter.RandomSplitter if random else _splitter.BestSplitter
    for r in seeds(seed):
        criterion = _criterion.Gini(1, NCLASS)
        split = typ(criterion, int(np.sqrt(X.shape[1])), 2, 0.0, InitialState(r), None)
        tree = _tree.Tree(X.shape[1], NCLASS, 1)
        # min_samples_split=max(2,2*min_samples_leaf)
        builder = _tree.DepthFirstTreeBuilder(split, 4, 2, 0.0, MAXINT, 0.0)
        builder.build(tree, X, Y, W, None)
        p += tree.predict(test)
    return p / 16


def fast(x, y, mult, xt, classes, seed):
    assert classes == 2
    c = np.bincount(y, weights=mult, minlength=classes)
    if c.min() == 0:
        raise original.Unsupported("missing_training_class")
    w = mult / (classes * c[y])
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2))
    sd[sd < 1e-12] = 1
    a, b = (x - mu) / sd, (xt - mu) / sd
    means = np.stack([classes * (w[y == j] @ a[y == j]) for j in range(classes)])
    top = np.argsort(-np.sum(means**2, axis=0), kind="stable")[:7]
    ps = []
    for C, cols in [(0.1, slice(None)), (1.0, top)]:
        model = LogisticRegression(C=C, max_iter=1000, tol=1e-6)
        model.fit(a[:, cols], y, sample_weight=100 * w)
        ps.append(model.predict_proba(b[:, cols]))
    ps.append(forest(a, b, y, 100 * w, seed, False))
    ps.append(forest(a[:, top], b[:, top], y, 100 * w, seed, True))
    return np.array(ps), ",".join(str(int(j)) for j in top)


def install():
    original.probabilities = fast
