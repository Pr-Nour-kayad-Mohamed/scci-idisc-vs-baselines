#!/usr/bin/env python3
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import subprocess
import time
from pathlib import Path
import numpy as np
from scipy import stats

def stable_softmax(z: np.ndarray, temp: float = 1.0) -> np.ndarray:
    zs = z / temp
    zs = zs - np.max(zs, axis=-1, keepdims=True)
    e = np.exp(zs)
    return e / np.sum(e, axis=-1, keepdims=True)

def jsd_bits(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(np.clip(a[mask], eps, 1.0) / np.clip(b[mask], eps, 1.0))))
    return float(np.clip(0.5 * kl(p, m) + 0.5 * kl(q, m), 0.0, 1.0))

def sorted_profile(p: np.ndarray, k_top: int) -> np.ndarray:
    ps = np.sort(p)[::-1]
    top = ps[:k_top]
    tail = np.array([max(0.0, 1.0 - float(np.sum(top)))])
    prof = np.concatenate([top, tail])
    return prof / max(np.sum(prof), 1e-12)

def baseline_entropy(logits: np.ndarray) -> np.ndarray:
    p = stable_softmax(logits)
    return -np.sum(p * np.log2(np.clip(p, 1e-12, 1.0)), axis=1)

def baseline_energy(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    m = np.max(logits / temp, axis=1)
    lse = m + np.log(np.sum(np.exp(logits / temp - m[:, None]), axis=1))
    return -(temp * lse)

def fit_mahalanobis(X_id: np.ndarray, reg: float = 1e-3):
    mu = np.mean(X_id, axis=0)
    cov = np.cov(X_id, rowvar=False) + reg * np.eye(X_id.shape[1])
    return mu, np.linalg.inv(cov)

def score_mahalanobis(X: np.ndarray, mu: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    d = X - mu
    return np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", d, inv_cov, d)))

def score_raw_jsd(logits: np.ndarray, q_raw: np.ndarray) -> np.ndarray:
    return np.array([jsd_bits(p, q_raw) for p in stable_softmax(logits)])

def score_kalman_innovation(scores_1d: np.ndarray, q_proc: float = 0.01, r_obs: float = 0.1) -> np.ndarray:
    x, p = float(scores_1d[0]), 1.0
    innov = np.zeros_like(scores_1d)
    for t, z in enumerate(scores_1d):
        p += q_proc
        innov[t] = abs(float(z) - x)
        k = p / (p + r_obs)
        x += k * (float(z) - x)
        p = (1.0 - k) * p
    return innov

def auroc_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u / (len(pos) * len(neg)))

def aupr_score(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(np.sum(y), 1)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(prec, rec))

def fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = np.sort(scores[y_true == 1]), scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = pos[int(math.floor(0.05 * len(pos)))]
    return float(np.mean(neg >= thr))

def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    return 1.0 if (n == 0 or k >= n) else float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))

def calibrate_threshold_cp_uncorrected(y_cal: np.ndarray, s_cal: np.ndarray, target_alpha: float = 0.05, conf_alpha: float = 0.05):
    candidates = np.unique(np.quantile(s_cal, np.linspace(0.01, 0.99, 100)))
    ood_scores = s_cal[y_cal == 1]
    n_ood = len(ood_scores)
    best_t, best_upper = float(candidates[0]), 1.0
    for t in candidates:
        ub = clopper_pearson_upper(int(np.sum(ood_scores <= t)), n_ood, alpha=conf_alpha)
        if ub <= target_alpha:
            best_t, best_upper = float(t), ub
    return best_t, best_upper

def delong_approx_pvalue(y_true: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> float:
    pos, neg = y_true == 1, y_true == 0
    X1, Y1, X2, Y2 = s1[pos], s1[neg], s2[pos], s2[neg]
    m, n = len(X1), len(Y1)
    if m < 2 or n < 2:
        return float("nan")
    def placements(X, Y):
        comp = (X[:, None] > Y[None, :]).astype(float) + 0.5 * (X[:, None] == Y[None, :]).astype(float)
        return np.mean(comp, axis=1), np.mean(comp, axis=0)
    v10_1, v01_1 = placements(X1, Y1)
    v10_2, v01_2 = placements(X2, Y2)
    var = np.var(v10_1 - v10_2, ddof=1) / m + np.var(v01_1 - v01_2, ddof=1) / n
    if var <= 0.0:
        return 1.0
    z = (float(np.mean(v10_1)) - float(np.mean(v10_2))) / math.sqrt(var)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))

def mcnemar_pvalue(y_true: np.ndarray, pred1: np.ndarray, pred2: np.ndarray) -> float:
    c1, c2 = pred1 == y_true, pred2 == y_true
    b, c = int(np.sum(c1 & ~c2)), int(np.sum(~c1 & c2))
    return 1.0 if (b + c) == 0 else float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)

def generate_dataset(seed: int, n_id: int = 300, n_ood: int = 300, vocab: int = 16):
    rng = np.random.default_rng(seed)
    base = np.linspace(5.0, -3.0, vocab)
    id_logits = base[None, :] + rng.normal(0.0, 0.45, size=(n_id, vocab))
    ood_flat = rng.normal(0.0, 0.6, size=(n_ood // 2, vocab))
    ood_noisy = base[None, :] + rng.normal(0.0, 2.2, size=(n_ood - n_ood // 2, vocab))
    X = np.vstack([id_logits, ood_flat, ood_noisy])
    y = np.concatenate([np.zeros(n_id, dtype=int), np.ones(n_ood, dtype=int)])
    idx = rng.permutation(len(y))
    return X[idx], y[idx]

def run_c_binary(bin_path: Path, X: np.ndarray, threshold_t: float, ref_profile: np.ndarray):
    buf = io.StringIO()
    for i, row in enumerate(X):
        buf.write(f"s{i}," + ",".join(f"{v:.8f}" for v in row) + "\n")
    ref_csv = ",".join(f"{v:.12f}" for v in ref_profile)
    proc = subprocess.run(
        [str(bin_path), "--stdin", f"{threshold_t:.8f}", ref_csv],
        input=buf.getvalue(), text=True, capture_output=True, check=True,
    )
    rows = list(csv.DictReader(io.StringIO(proc.stdout)))
    return (
        np.array([float(r["i_disc"]) for r in rows]),
        np.array([float(r["latency_us"]) for r in rows]),
    )

def evaluate_d3_lead_time(seed: int, bin_path: Path, use_c: bool, ref_b: np.ndarray, thr_idisc: float, thr_entropy: float, k_top: int = 4):
    rng = np.random.default_rng(seed + 50000)
    vocab, n_trajectories, n_steps = 16, 100, 50
    base = np.linspace(5.0, -3.0, vocab)
    lead_times, early_wins = [], 0
    for _ in range(n_trajectories):
        sigmas = np.linspace(0.45, 2.8, n_steps)
        traj = np.array([base + rng.normal(0.0, s, size=vocab) for s in sigmas])
        if use_c:
            s_idisc, _ = run_c_binary(bin_path, traj, thr_idisc, ref_b)
        else:
            s_idisc = np.array([jsd_bits(sorted_profile(p, k_top), ref_b) for p in stable_softmax(traj)])
        s_ent = baseline_entropy(traj)
        t_idisc = int(np.where(s_idisc > thr_idisc)[0][0]) if np.any(s_idisc > thr_idisc) else n_steps
        t_ent = int(np.where(s_ent > thr_entropy)[0][0]) if np.any(s_ent > thr_entropy) else n_steps
        if t_idisc < t_ent:
            early_wins += 1
        lead_times.append(t_ent - t_idisc)
    return {
        "seed": seed,
        "d3_median_lead_steps": float(np.median(lead_times)),
        "d3_early_detection_rate": round(early_wins / n_trajectories, 4),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, default=Path("./bench_runner"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2026])
    parser.add_argument("--k-top", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.bin = args.bin.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_rows, d3_rows = [], []
    use_c = args.bin.exists()

    for seed in args.seeds:
        X_cal, y_cal = generate_dataset(seed)
        X_tst, y_tst = generate_dataset(seed + 10000)
        P_cal_id = stable_softmax(X_cal[y_cal == 0])
        q_raw = np.mean(P_cal_id, axis=0)
        ref_b = np.mean([sorted_profile(p, args.k_top) for p in P_cal_id], axis=0)

        if use_c:
            s_idisc_cal, _ = run_c_binary(args.bin, X_cal, 0.15, ref_b)
            s_idisc_tst, lat_idisc = run_c_binary(args.bin, X_tst, 0.15, ref_b)
            idisc_source = "c_binary"
            p50, p95, p99 = [float(np.percentile(lat_idisc, q)) for q in (50, 95, 99)]
        else:
            t0 = time.perf_counter_ns()
            s_idisc_cal = np.array([jsd_bits(sorted_profile(p, args.k_top), ref_b) for p in stable_softmax(X_cal)])
            s_idisc_tst = np.array([jsd_bits(sorted_profile(p, args.k_top), ref_b) for p in stable_softmax(X_tst)])
            p50 = p95 = p99 = float((time.perf_counter_ns() - t0) / 1000.0 / len(X_tst))
            idisc_source = "python_mirror"

        mu, inv_cov = fit_mahalanobis(X_cal[y_cal == 0])
        methods = {
            "I_disc_B": (s_idisc_cal, s_idisc_tst, (p50, p95, p99)),
            "Entropy": (baseline_entropy(X_cal), baseline_entropy(X_tst), (0.0, 0.0, 0.0)),
            "Energy": (baseline_energy(X_cal), baseline_energy(X_tst), (0.0, 0.0, 0.0)),
            "Mahalanobis": (score_mahalanobis(X_cal, mu, inv_cov), score_mahalanobis(X_tst, mu, inv_cov), (0.0, 0.0, 0.0)),
            "Raw_JSD": (score_raw_jsd(X_cal, q_raw), score_raw_jsd(X_tst, q_raw), (0.0, 0.0, 0.0)),
            "Kalman_Innov": (score_kalman_innovation(baseline_entropy(X_cal)), score_kalman_innovation(baseline_entropy(X_tst)), (0.0, 0.0, 0.0)),
        }

        thr_idisc, _ = calibrate_threshold_cp_uncorrected(y_cal, s_idisc_cal)
        thr_ent, _ = calibrate_threshold_cp_uncorrected(y_cal, methods["Entropy"][0])
        pred_idisc = (s_idisc_tst > thr_idisc).astype(int)
        thr_i_d3 = float(np.quantile(s_idisc_cal[y_cal == 0], 0.95))
        thr_e_d3 = float(np.quantile(baseline_entropy(X_cal)[y_cal == 0], 0.95))
        d3_rows.append(evaluate_d3_lead_time(seed, args.bin, use_c, ref_b, thr_i_d3, thr_e_d3, args.k_top))

        for name, (s_cal, s_tst, (lp50, lp95, lp99)) in methods.items():
            thr, cp_ub = calibrate_threshold_cp_uncorrected(y_cal, s_cal)
            pred = (s_tst > thr).astype(int)
            all_rows.append({
                "seed": seed,
                "method": name,
                "source": idisc_source if name == "I_disc_B" else "python_baseline",
                "auroc": round(auroc_score(y_tst, s_tst), 6),
                "aupr": round(aupr_score(y_tst, s_tst), 6),
                "fpr95": round(fpr_at_95_tpr(y_tst, s_tst), 6),
                "thr_cp_uncorrected": round(thr, 6),
                "cp_upper_fa_uncorrected": round(cp_ub, 6),
                "id_abstain_rate": round(float(np.mean(s_tst[y_tst == 0] > thr)), 6),
                "ood_false_approve_rate": round(float(np.mean(s_tst[y_tst == 1] <= thr)), 6),
                "delong_p_vs_idisc": 1.0 if name == "I_disc_B" else round(delong_approx_pvalue(y_tst, s_idisc_tst, s_tst), 6),
                "mcnemar_p_vs_idisc": 1.0 if name == "I_disc_B" else round(mcnemar_pvalue(y_tst, pred_idisc, pred), 6),
                "latency_p50_us": round(lp50, 3),
                "latency_p95_us": round(lp95, 3),
                "latency_p99_us": round(lp99, 3),
            })

    csv_path = args.out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    summary_obj = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bin_path": str(args.bin),
        "source": idisc_source,
        "seeds": args.seeds,
        "csv": str(csv_path),
        "csv_sha256": csv_sha,
        "rows": len(all_rows),
        "d3": d3_rows,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    with (args.out_dir / "run_history.jsonl").open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(summary_obj) + "\n")
    print(f"Written: {csv_path} ({len(all_rows)} rows) | CSV SHA-256: {csv_sha}")

if __name__ == "__main__":
    main()
