"""
The pair tables and the bootstrap statistic of src/agreement_models.py, as functions, so that other analyses can use
them on a subset of the reads (src/agreement_strata.py) or on subsets of the models (src/agreement_jackknife.py).

With the whole set of reads, the statistic and the bootstrap equal those of src/agreement_models.py (same
random-number sequence); the two scripts above check this against the stored results.
"""

import itertools

import numpy as np

from agreement_models import load, pair_rho


def load_arms(files, arm_a=32, arm_b=4, any_perm_seed=False):
    """The records of the two precisions, sorted by seed; every record explains the same reads."""
    runs = [load(path) for path in files]
    runs = [r for r in runs if any_perm_seed or r["meta"]["perm_seed"] == 0]
    A = sorted((r for r in runs if r["meta"]["bits"] == arm_a), key=lambda r: r["meta"]["seed"])
    B = sorted((r for r in runs if r["meta"]["bits"] == arm_b), key=lambda r: r["meta"]["seed"])
    assert all(np.array_equal(A[0]["read_index"], r["read_index"]) for r in A + B), "different reads"
    return A, B


class PairTables:
    """Agreement of every pair of models on every read (NaN where the read has fewer than 12 5-mers)."""

    def __init__(self, A, B, matched):
        self.matched = matched
        self.seeds_a = np.array([r["meta"]["seed"] for r in A])
        self.seeds_b = np.array([r["meta"]["seed"] for r in B])
        self.na, self.nb = len(A), len(B)
        self.cluster_ids, self.cluster_of = np.unique(A[0]["cluster"], return_inverse=True)
        self.nc = len(self.cluster_ids)
        self.rho_a = {(i, j): pair_rho(A[i], A[j]) for i, j in itertools.combinations(range(self.na), 2)}
        self.rho_b = {(i, j): pair_rho(B[i], B[j]) for i, j in itertools.combinations(range(self.nb), 2)} if matched else {}
        self.rho_x = {(i, j): pair_rho(A[i], B[j]) for i in range(self.na) for j in range(self.nb)
                      if self.seeds_a[i] != self.seeds_b[j]}

    def sums(self, mask=None):
        """Sums and counts of the agreements per cluster (species), over the reads where `mask` is true."""
        nc, cluster_of = self.nc, self.cluster_of

        def per_cluster(rho):
            valid = ~np.isnan(rho)
            if mask is not None:
                valid &= mask
            return (np.bincount(cluster_of[valid], weights=rho[valid], minlength=nc),
                    np.bincount(cluster_of[valid], minlength=nc).astype(float))

        out = {}
        for name, shape, table in (("A", (self.na, self.na), self.rho_a), ("B", (self.nb, self.nb), self.rho_b),
                                   ("X", (self.na, self.nb), self.rho_x)):
            S, C = np.zeros(shape + (nc,)), np.zeros(shape + (nc,))
            for (i, j), rho in table.items():
                s, c = per_cluster(rho)
                S[i, j], C[i, j] = s, c
                if name != "X":
                    S[j, i], C[j, i] = s, c
            out[name] = (S, C)
        return out


class Statistic:
    """Cross-pair mean minus baseline mean for cluster weights w and drawn models ia, ib (agreement_models.py)."""

    def __init__(self, tables, sums, matched):
        self.t, self.s, self.matched = tables, sums, matched

    def parts(self, w, ia, ib):
        """(baseline of the first precision, baseline of the second, cross-pair mean) for the drawn models."""
        (SA, CA), (SB, CB), (SX, CX) = self.s["A"], self.s["B"], self.s["X"]
        pa = (SA @ w) / np.maximum(CA @ w, 1e-12)
        px = (SX @ w) / np.maximum(CX @ w, 1e-12)
        valid_a = (ia[:, None] != ia[None, :]) & (CA[np.ix_(ia, ia)].sum(2) > 0)
        base_a = pa[np.ix_(ia, ia)][valid_a].mean()
        base_b = np.nan
        if self.matched:
            pb = (SB @ w) / np.maximum(CB @ w, 1e-12)
            valid_b = (ib[:, None] != ib[None, :]) & (CB[np.ix_(ib, ib)].sum(2) > 0)
            base_b = pb[np.ix_(ib, ib)][valid_b].mean()
        valid_x = (self.t.seeds_a[ia][:, None] != self.t.seeds_b[ib][None, :]) & (CX[np.ix_(ia, ib)].sum(2) > 0)
        return base_a, base_b, px[np.ix_(ia, ib)][valid_x].mean()

    def __call__(self, w, ia, ib):
        base_a, base_b, cross = self.parts(w, ia, ib)
        base = float(np.sqrt(base_a * base_b)) if self.matched else base_a
        return cross - base, base


def bootstrap(stat, nc, models_a, models_b, draws=4000, seed=0):
    """Percentile bootstrap over clusters, over models and over both, as in agreement_models.py.

    models_a, models_b: the indices of the models taken into account (all of them, or all but one seed).
    Returns {"clusters": array, "models": array, "both": array} of the statistic in each draw.
    """
    models_a, models_b = np.asarray(models_a), np.asarray(models_b)
    na, nb = len(models_a), len(models_b)
    ones = np.ones(nc)
    rng = np.random.default_rng(seed)
    out = {"clusters": [], "models": [], "both": []}
    for _ in range(draws):
        w = np.bincount(rng.integers(nc, size=nc), minlength=nc).astype(float)
        ia, ib = models_a[rng.integers(na, size=na)], models_b[rng.integers(nb, size=nb)]
        if len(set(ia)) > 1 and (not stat.matched or len(set(ib)) > 1):
            out["models"].append(stat(ones, ia, ib)[0])
            out["both"].append(stat(w, ia, ib)[0])
        out["clusters"].append(stat(w, models_a, models_b)[0])
    return {k: np.array(v) for k, v in out.items()}
