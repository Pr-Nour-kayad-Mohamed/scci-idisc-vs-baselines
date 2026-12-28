#!/usr/bin/env python3
import argparse, csv, hashlib, os
import numpy as np

SEEDS = [42, 1337, 2026, 7777, 9001]
V, K_TOP = 16, 4

def gen(seed, regime, n_id=400, n_ood=400):
    rng = np.random.default_rng(seed)
    base = np.linspace(5.0, -3.0, V)
    idl = base[None, :] + rng.normal(0.0, 0.45, (n_id, V))
    flat = rng.normal(0.0, 0.6, (n_ood // 2, V))
    noisy = base[None, :] + rng.normal(0.0, 2.2, (n_ood - n_ood // 2, V))
    ood = np.vstack([flat, noisy])
    if regime == "permuted":
        prng = np.random.default_rng(seed + 555)
        idl = np.array([r[prng.permutation(V)] for r in idl])
        ood = np.array([r[prng.permutation(V)] for r in ood])
    return idl, ood

def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

def jsd_bits(p, q, eps=1e-12):
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(np.clip(a, eps, 1) / np.clip(b, eps, 1)), 0.0), axis=-1)
    return np.clip(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0, 1.0)

def sorted_profile(P):
    ps = -np.sort(-P, axis=1)
    top = ps[:, :K_TOP]
    prof = np.hstack([top, np.clip(1.0 - top.sum(1, keepdims=True), 0.0, 1.0)])
    return prof / prof.sum(1, keepdims=True)

def auroc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = int(y.sum()); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)

def fpr95(y, s):
    pos = np.sort(s[y == 1]); neg = s[y == 0]
    return float(np.mean(neg >= pos[int(np.floor(0.05 * len(pos)))]))

def scores(cal, te):
    P_cal, P_te = softmax(cal), softmax(te)
    mu = cal.mean(0); Ci = np.linalg.inv(np.cov(cal, rowvar=False) + 1e-3 * np.eye(V))
    maha = lambda x: np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", x - mu, Ci, x - mu)))
    q_raw = P_cal.mean(0)
    ref_b = sorted_profile(P_cal).mean(0)
    ent = lambda x: -(softmax(x) * np.log2(np.clip(softmax(x), 1e-12, 1))).sum(1)
    def energy(x):
        m = x.max(1); return -(m + np.log(np.exp(x - m[:, None]).sum(1)))
    return {
        "Mahalanobis": maha(te),
        "Raw_JSD": jsd_bits(P_te, q_raw[None, :]),
        "I_disc_B_mirror": jsd_bits(sorted_profile(P_te), ref_b[None, :]),
        "Entropy": ent(te),
        "Energy": energy(te),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/d4_permuted.csv")
    a = ap.parse_args()
    rows = []
    for regime in ("fixed", "permuted"):
        for seed in SEEDS:
            idc, _ = gen(seed, regime)
            idt, ood = gen(seed + 10000, regime)
            te = np.vstack([idt, ood]); y = np.r_[np.zeros(len(idt)), np.ones(len(ood))].astype(int)
            for name, s in scores(idc, te).items():
                rows.append(dict(regime=regime, seed=seed, method=name, source="python_mirror",
                                 auroc=round(float(auroc(y, s)), 6), fpr95=round(fpr95(y, s), 6)))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("method | regime | mean AUROC | mean FPR@95")
    for m in dict.fromkeys(r["method"] for r in rows):
        for reg in ("fixed", "permuted"):
            sel = [r for r in rows if r["method"] == m and r["regime"] == reg]
            print(f"{m:16s} {reg:9s} {np.mean([r['auroc'] for r in sel]):.4f} {np.mean([r['fpr95'] for r in sel]):.4f}")
    print("SHA-256", a.out, hashlib.sha256(open(a.out, "rb").read()).hexdigest())

if __name__ == "__main__":
    main()
