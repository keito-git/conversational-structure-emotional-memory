"""Review round 2, items 7 and 8 (Major comments 2 and 3).

Part 1 (absorption): within-speaker permutation (W1) compares a speaker's
adjacent own turns with the average over all pairs of that speaker's turns.
If the speaker's own centred labels are stationary with covariance c(h) at own-
turn lag h, the expected W1 excess at adjacent own turns is
    c(1) - B_n,   B_n = 2/(n(n-1)) sum_{h=1}^{n-1} (n-h) c(h).
A stable state adds the same constant to every c(h) and cancels. For copy-type
carry-over, c(h) = rho^h c(0), so the recovered share is
    R(n, rho) = 1 - 2/(n(n-1)) sum_{h=1}^{n-1} (n-h) rho^(h-1).
We check the formula on simulated alternating dyads (n turns per speaker) and
predict the recovered share on the real speaker schedules of three corpora.

Part 2 (identifiability): Model A (stable state) theta ~ Dirichlet(a mu), labels iid
from theta. Model B (carry-over) y_1 ~ mu; y_t = y_{t-1} w.p. rho, else ~ mu.
With rho = 1/(a+1) the two models give the same distribution for any two turns of a
speaker (exact). We measure, for n turns per speaker, how well four decision rules
separate the models at a 5% false-alarm rate under A: the oracle likelihood ratio with
known parameters, a fitted likelihood comparison (one parameter each), a Markov decay
statistic (agreement at own lag 1 minus own lag 2), and the W1 excess. Two designs:
one dialogue of two speakers, and samples with a fixed total of 2,000 turns.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.special import gammaln

import r1_common as c

K = 7
RNG = np.random.default_rng(20261225)
lab = np.concatenate([p for p, _ in c.load_turn("iemocap_impro")]).argmax(1)
MU = np.bincount(lab, minlength=K) / len(lab); MU = (MU + 0.01) / (MU + 0.01).sum()


def R(n, rho):
    if n < 2:
        return np.nan
    h = np.arange(1, n)
    return 1 - 2 / (n * (n - 1)) * ((n - h) * rho ** (h - 1)).sum()


def gen_A(N, n, a, rng):
    th = rng.dirichlet(a * MU, N)
    u = rng.random((N, n, 1)); cdf = th.cumsum(1)[:, None, :]
    return (u > cdf).sum(2).clip(0, K - 1)


def gen_B(N, n, rho, rng, base=None):
    cdf = np.cumsum(MU) if base is None else base.cumsum(1)[:, None, :]
    y = np.zeros((N, n), int)
    for t in range(n):
        u = rng.random(N)
        fresh = (u[:, None] > (np.cumsum(MU)[None, :] if base is None else base.cumsum(1))).sum(1).clip(0, K - 1)
        if t == 0:
            y[:, 0] = fresh
        else:
            cp = rng.random(N) < rho
            y[:, t] = np.where(cp, y[:, t - 1], fresh)
    return y


def w1_excess(Y):
    """Pooled W1 excess at adjacent own turns, centring at the pooled mean (as in the paper)."""
    Z = np.eye(K)[Y]; m = Z.reshape(-1, K).mean(0); Z = Z - m
    adj = (Z[:, :-1] * Z[:, 1:]).sum(2).sum(1)
    S = Z.sum(1); Q = (Z ** 2).sum(2).sum(1); n = Y.shape[1]
    lpo = ((S ** 2).sum(1) - Q) / (n * (n - 1))
    var = (Z ** 2).sum(2).mean()
    if var < 1e-12:  # all labels identical: no information
        return 0.0
    return (adj.sum() / (Y.shape[0] * (n - 1)) - lpo.mean()) / var


def part1():
    out = {"synthetic": {}, "corpus": {}}
    for rho in (0.3, 0.8):
        for n in (2, 3, 4, 5, 10, 20, 50):
            N = max(2000, 40000 // n)
            Y = gen_B(N, n, rho, RNG)
            hat = w1_excess(Y)
            out["synthetic"][f"rho{rho}|n{n}"] = dict(hat_over_true=float(hat / rho), theory=float(R(n, rho)))
            print(f"rho={rho} n={n:2d}: W1 excess / true = {hat / rho:.3f}   theory R = {R(n, rho):.3f}")
    for corpus in ("iemocap_impro", "m3ed", "emotionlines_friends", "dailydialog_llm", "emorynlp"):
        ns = []
        for _, s in c.load_turn(corpus):
            _, cnt = np.unique(s, return_counts=True); ns += list(cnt)
        ns = np.array(ns); w = np.clip(ns - 1, 0, None)
        pred = {rho: float(sum(wi * R(ni, rho) for ni, wi in zip(ns, w) if ni >= 2) / w.sum()) for rho in (0.3, 0.8)}
        out["corpus"][corpus] = dict(median_turns_per_speaker=float(np.median(ns)), share_n2=float((ns == 2).mean()),
                                     pairs_from_n_le_3=float(w[ns <= 3].sum() / w.sum()), pred_rho03=pred[0.3], pred_rho08=pred[0.8])
        print(corpus, out["corpus"][corpus])
    return out


def loglik_A(Y, agrid):
    cnt = np.stack([(Y == k).sum(1) for k in range(K)], 1)  # N x K
    n = Y.shape[1]
    ll = []
    for a in agrid:
        ll.append((gammaln(a) - gammaln(a + n) + (gammaln(a * MU + cnt) - gammaln(a * MU)).sum(1)))
    return np.array(ll)  # G x N


def loglik_B(Y, rgrid):
    same = (Y[:, 1:] == Y[:, :-1]); m = MU[Y[:, 1:]]
    ll0 = np.log(MU[Y[:, 0]])
    return np.array([ll0 + np.log(r * same + (1 - r) * m).sum(1) for r in rgrid])


def stats(Y, a, rho, agrid, rgrid):
    """per-sample statistics; Y has shape (S, N, n): S samples of N speaker sequences."""
    S = Y.shape[0]; res = {k: np.zeros(S) for k in ("oracle", "fitted", "decay", "w1")}
    for i in range(S):
        y = Y[i]
        res["oracle"][i] = (loglik_B(y, [rho])[0] - loglik_A(y, [a])[0]).sum()
        res["fitted"][i] = loglik_B(y, rgrid).sum(1).max() - loglik_A(y, agrid).sum(1).max()
        if y.shape[1] >= 3:
            res["decay"][i] = (y[:, 1:] == y[:, :-1]).mean() - (y[:, 2:] == y[:, :-2]).mean()
        res["w1"][i] = w1_excess(y)
    return res


def part2():
    out = {}
    agrid = np.exp(np.linspace(np.log(0.05), np.log(200), 60)); rgrid = np.linspace(0.0, 0.98, 50)
    for rho in (0.3, 0.6):
        a = 1 / rho - 1
        for design in ("one_dialogue", "fixed_2000_turns"):
            for n in (2, 3, 5, 10, 20, 50, 100):
                N = 2 if design == "one_dialogue" else max(2, 2000 // n)
                S = 400 if design == "one_dialogue" else 200
                YA = np.stack([gen_A(N, n, a, RNG) for _ in range(S)])
                YB = np.stack([gen_B(N, n, rho, RNG) for _ in range(S)])
                sA, sB = stats(YA, a, rho, agrid, rgrid), stats(YB, a, rho, agrid, rgrid)
                row = {}
                for k in sA:
                    thr = np.quantile(sA[k], 0.95)
                    row[k] = float((sB[k] > thr).mean()) if np.ptp(sA[k]) > 0 or np.ptp(sB[k]) > 0 else 0.05
                if design == "one_dialogue":
                    row["kl_per_speaker_nats"] = float(sB["oracle"].mean() / N)
                out[f"rho{rho}|{design}|n{n}"] = row
                print(f"rho={rho} {design:16s} n={n:3d} N={N:4d}  power at 5%: " + "  ".join(f"{k} {v:.2f}" for k, v in row.items()), flush=True)
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "part2":
        res = json.loads((c.OUT / "r2_absorption_identifiability.json").read_text()); res["part2"] = part2()
    else:
        res = {"part1": part1(), "part2": part2()}
    (c.OUT / "r2_absorption_identifiability.json").write_text(json.dumps(res, indent=1))
