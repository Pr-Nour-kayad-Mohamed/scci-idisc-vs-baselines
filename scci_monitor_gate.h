#ifndef SCCI_MONITOR_GATE_H
#define SCCI_MONITOR_GATE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MON_STATUS_OK = 0,
    MON_STATUS_ERR_INPUT = 1,
    MON_STATUS_ERR_NONFINITE = 2,
    MON_STATUS_ERR_BOUNDS = 3,
    MON_STATUS_ERR_NORM = 4
} mon_status_t;

typedef enum {
    MON_DECISION_ABSTAIN = 0,
    MON_DECISION_APPROVE = 1
} mon_decision_t;

typedef struct {
    size_t k_top;
    double threshold_t;
    double mag_bound_m;
    double sum_eps;
    double clamp_eps;
    uint32_t config_version;
    const double *ref_profile;
} mon_config_t;

typedef struct {
    mon_status_t status;
    int stability;
    double i_disc;
} mon_result_t;

typedef struct {
    uint32_t config_version;
    mon_result_t monitor;
    mon_decision_t decision;
    int fallback_invoked;
} mon_lock_record_t;

mon_result_t scci_monitor_eval(
    const double *logits,
    size_t n_logits,
    const double *hidden,
    size_t n_hidden,
    const mon_config_t *cfg
);

void scci_lock_step(
    const double *logits,
    size_t n_logits,
    const double *hidden,
    size_t n_hidden,
    const mon_config_t *cfg,
    mon_lock_record_t *out_rec
);

#ifdef __cplusplus
}
#endif

#endif
