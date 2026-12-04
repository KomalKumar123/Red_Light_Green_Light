"""Dependency-free ML pieces (NumPy only).

Used when scikit-learn is not importable (for example when Windows Smart App
Control blocks its compiled modules). Provides:

  ExtraTreesLite  - extremely randomised trees ensemble (Random-Forest family)
  group_shuffle_split, group_kfold, accuracy, precision_recall_f1,
  confusion_matrix
"""
import numpy as np


class ExtraTreesLite:
    """Extremely randomised trees: random feature subset and random split
    thresholds at each node, best Gini split kept. Fast in pure NumPy."""

    def __init__(self, n_estimators=150, max_depth=20, min_samples_leaf=2,
                 max_features="sqrt", n_thresholds=3, class_weight="balanced", random_state=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_thresholds = n_thresholds
        self.class_weight = class_weight
        self.random_state = random_state

    # ------------------------------------------------------------ training
    def fit(self, X, y):
        X = np.asarray(X, np.float32)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        n, F = X.shape
        C = len(self.classes_)
        w = np.ones(n, np.float64)
        if self.class_weight == "balanced":
            cnt = np.bincount(yi, minlength=C).astype(np.float64)
            w = (n / (C * np.maximum(cnt, 1)))[yi]
        Y = np.zeros((n, C), np.float64)
        Y[np.arange(n), yi] = w
        m = max(1, int(np.sqrt(F))) if self.max_features == "sqrt" else int(self.max_features)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp = np.zeros(F, np.float64)
        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, n)          # bootstrap, as in Random Forest
            self.trees_.append(self._grow(X[boot], Y[boot], m, rng, imp))
        self.n_features_in_ = F
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        return self

    def _grow(self, X, Y, m, rng, imp):
        F = X.shape[1]
        feat, thr, left, right, value = [], [], [], [], []

        def new_node():
            feat.append(-1)
            thr.append(0.0)
            left.append(-1)
            right.append(-1)
            value.append(None)
            return len(feat) - 1

        root = new_node()
        stack = [(root, np.arange(len(X)), 0)]
        while stack:
            node, idx, depth = stack.pop()
            tot = Y[idx].sum(axis=0)
            value[node] = tot / max(tot.sum(), 1e-12)
            if (depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf
                    or (tot > 0).sum() <= 1):
                continue
            feats = rng.choice(F, size=min(m, F), replace=False)
            Xs = X[idx][:, feats]                                   # (n, m)
            lo, hi = Xs.min(axis=0), Xs.max(axis=0)
            ok = hi > lo
            if not ok.any():
                continue
            feats, Xs, lo, hi = feats[ok], Xs[:, ok], lo[ok], hi[ok]
            k = self.n_thresholds
            ths = lo[None, :] + rng.random((k, len(feats))) * (hi - lo)[None, :]   # (k, m)
            Yn = Y[idx]
            best = (np.inf, None, None)
            parent_g = _gini(tot[None, :])[0] * tot.sum()
            for j in range(k):
                L = Xs <= ths[j][None, :]                           # (n, m)
                lc = L.T.astype(np.float64) @ Yn                    # (m, C)
                rc = tot[None, :] - lc
                nl, nr = L.sum(axis=0), (~L).sum(axis=0)
                score = _gini(lc) * lc.sum(axis=1) + _gini(rc) * rc.sum(axis=1)
                score[(nl < self.min_samples_leaf) | (nr < self.min_samples_leaf)] = np.inf
                b = int(np.argmin(score))
                if score[b] < best[0]:
                    best = (score[b], b, ths[j][b])
            if best[1] is None or not np.isfinite(best[0]):
                continue
            f = int(feats[best[1]])
            imp[f] += parent_g - best[0]
            go_left = X[idx, f] <= best[2]
            feat[node], thr[node] = f, float(best[2])
            l_node, r_node = new_node(), new_node()
            left[node], right[node] = l_node, r_node
            stack.append((l_node, idx[go_left], depth + 1))
            stack.append((r_node, idx[~go_left], depth + 1))
        return (np.array(feat, np.int32), np.array(thr, np.float32), np.array(left, np.int32),
                np.array(right, np.int32), np.stack(value).astype(np.float32))

    # ------------------------------------------------------------ inference
    def predict_proba(self, X):
        X = np.asarray(X, np.float32)
        out = np.zeros((len(X), len(self.classes_)), np.float64)
        rows = np.arange(len(X))
        for feat, thr, left, right, value in self.trees_:
            node = np.zeros(len(X), np.int32)
            while True:
                active = feat[node] >= 0
                if not active.any():
                    break
                a = rows[active]
                n = node[active]
                go = X[a, feat[n]] <= thr[n]
                node[active] = np.where(go, left[n], right[n])
            out += value[node]
        return out / len(self.trees_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _gini(counts):
    s = counts.sum(axis=1)
    p = counts / np.maximum(s, 1e-12)[:, None]
    return 1.0 - (p * p).sum(axis=1)


# ---------------------------------------------------------------- splits
def group_shuffle_split(groups, test_size=0.25, seed=0):
    g = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(g)
    n_test = max(1, int(round(len(g) * test_size)))
    test = np.isin(groups, g[:n_test])
    return np.where(~test)[0], np.where(test)[0]


def group_kfold(groups, k):
    g = np.unique(groups)
    sizes = {x: int((groups == x).sum()) for x in g}
    folds = [[] for _ in range(k)]
    load = np.zeros(k)
    for x in sorted(g, key=lambda x: -sizes[x]):       # balance fold sizes
        j = int(np.argmin(load))
        folds[j].append(x)
        load[j] += sizes[x]
    for f in folds:
        test = np.isin(groups, f)
        yield np.where(~test)[0], np.where(test)[0]


# ---------------------------------------------------------------- metrics
def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p))) if len(y) else 0.0


def confusion_matrix(y, p, labels):
    ix = {c: i for i, c in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for a, b in zip(y, p):
        if a in ix and b in ix:
            m[ix[a], ix[b]] += 1
    return m


def precision_recall_f1(y, p, labels):
    m = confusion_matrix(y, p, labels)
    tp = np.diag(m).astype(float)
    prec = np.divide(tp, m.sum(axis=0), out=np.zeros_like(tp), where=m.sum(axis=0) > 0)
    rec = np.divide(tp, m.sum(axis=1), out=np.zeros_like(tp), where=m.sum(axis=1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1, m.sum(axis=1)
