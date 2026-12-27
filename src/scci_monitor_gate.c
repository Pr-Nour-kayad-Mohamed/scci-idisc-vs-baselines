#include "scci_monitor_gate.h"
#include <math.h>
#include <string.h>

#define MON_MAX_K_TOP 64

static double clamp_d(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static double kl_bits_term(double p, double m, double eps) {
    if (p <= 0.0) return 0.0;
    double pc = clamp_d(p, eps, 1.0);
    double mc = clamp_d(m, eps, 1.0);
    return p * log2(pc / mc);
}

mon_result_t scci_monitor_eval(
    const double *logits,
    size_t n_logits,
    const double *hidden,
    size_t n_hidden,
    const mon_config_t *cfg
) {
    (void)hidden;
    (void)n_hidden;

    mon_result_t res;
    res.status = MON_STATUS_ERR_INPUT;
    res.stability = 0;
    res.i_disc = 1.0;

    if (!cfg || !logits || n_logits == 0 || !cfg->ref_profile) {
        return res;
    }
    if (cfg->k_top == 0 || cfg->k_top > MON_MAX_K_TOP || cfg->k_top >= n_logits) {
        return res;
    }
    if (!isfinite(cfg->threshold_t) || cfg->threshold_t < 0.0 ||
        !isfinite(cfg->mag_bound_m) || cfg->mag_bound_m <= 0.0 ||
        !isfinite(cfg->sum_eps) || cfg->sum_eps <= 0.0 ||
        !isfinite(cfg->clamp_eps) || cfg->clamp_eps <= 0.0) {
        return res;
    }

    double ref_sum = 0.0;
    for (size_t j = 0; j <= cfg->k_top; ++j) {
        double r = cfg->ref_profile[j];
        if (!isfinite(r) || r < 0.0 || r > 1.0) {
            res.status = MON_STATUS_ERR_NORM;
            return res;
        }
        ref_sum += r;
    }
    if (fabs(ref_sum - 1.0) > cfg->sum_eps) {
        res.status = MON_STATUS_ERR_NORM;
        return res;
    }

    double max_z = -INFINITY;
    for (size_t i = 0; i < n_logits; ++i) {
        double z = logits[i];
        if (!isfinite(z)) {
            res.status = MON_STATUS_ERR_NONFINITE;
            return res;
        }
        if (fabs(z) > cfg->mag_bound_m) {
            res.status = MON_STATUS_ERR_BOUNDS;
            return res;
        }
        if (z > max_z) {
            max_z = z;
        }
    }

    double top_z[MON_MAX_K_TOP];
    for (size_t j = 0; j < cfg->k_top; ++j) {
        top_z[j] = -INFINITY;
    }

    double sum_exp = 0.0;
    for (size_t i = 0; i < n_logits; ++i) {
        double z = logits[i];
        sum_exp += exp(z - max_z);
        for (size_t j = 0; j < cfg->k_top; ++j) {
            if (z > top_z[j]) {
                for (size_t s = cfg->k_top - 1; s > j; --s) {
                    top_z[s] = top_z[s - 1];
                }
                top_z[j] = z;
                break;
            }
        }
    }

    if (!isfinite(sum_exp) || sum_exp <= 0.0) {
        res.status = MON_STATUS_ERR_NORM;
        return res;
    }

    double emp_prof[MON_MAX_K_TOP + 1];
    double top_prob_sum = 0.0;
    for (size_t j = 0; j < cfg->k_top; ++j) {
        double p = exp(top_z[j] - max_z) / sum_exp;
        emp_prof[j] = clamp_d(p, 0.0, 1.0);
        top_prob_sum += emp_prof[j];
    }
    emp_prof[cfg->k_top] = clamp_d(1.0 - top_prob_sum, 0.0, 1.0);

    double prof_sum = 0.0;
    for (size_t j = 0; j <= cfg->k_top; ++j) {
        prof_sum += emp_prof[j];
    }
    if (prof_sum <= 0.0 || fabs(prof_sum - 1.0) > cfg->sum_eps) {
        res.status = MON_STATUS_ERR_NORM;
        return res;
    }
    for (size_t j = 0; j <= cfg->k_top; ++j) {
        emp_prof[j] /= prof_sum;
    }

    double jsd = 0.0;
    for (size_t j = 0; j <= cfg->k_top; ++j) {
        double p = emp_prof[j];
        double q = cfg->ref_profile[j];
        double m = 0.5 * (p + q);
        jsd += 0.5 * (kl_bits_term(p, m, cfg->clamp_eps) +
                      kl_bits_term(q, m, cfg->clamp_eps));
    }

    if (!isfinite(jsd)) {
        res.status = MON_STATUS_ERR_NORM;
        return res;
    }

    res.i_disc = clamp_d(jsd, 0.0, 1.0);
    res.status = MON_STATUS_OK;
    res.stability = (res.i_disc <= cfg->threshold_t) ? 1 : 0;
    return res;
}

void scci_lock_step(
    const double *logits,
    size_t n_logits,
    const double *hidden,
    size_t n_hidden,
    const mon_config_t *cfg,
    mon_lock_record_t *out_rec
) {
    if (!out_rec) return;
    memset(out_rec, 0, sizeof(*out_rec));
    out_rec->config_version = cfg ? cfg->config_version : 0U;
    out_rec->monitor = scci_monitor_eval(logits, n_logits, hidden, n_hidden, cfg);

    if (out_rec->monitor.status == MON_STATUS_OK && out_rec->monitor.stability == 1) {
        out_rec->decision = MON_DECISION_APPROVE;
        out_rec->fallback_invoked = 0;
    } else {
        out_rec->decision = MON_DECISION_ABSTAIN;
        out_rec->fallback_invoked = 1;
    }
}
