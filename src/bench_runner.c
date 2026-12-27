#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "scci_monitor_gate.h"

static uint64_t now_ns(void) {
    struct timespec ts;
#ifdef CLOCK_MONOTONIC_RAW
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void emit_csv_row(
    const char *label,
    const double *logits,
    size_t n_logits,
    const mon_config_t *cfg
) {
    mon_lock_record_t rec;
    memset(&rec, 0, sizeof(rec));
    uint64_t t0 = now_ns();
    scci_lock_step(logits, n_logits, NULL, 0, cfg, &rec);
    uint64_t t1 = now_ns();
    double latency_us = (double)(t1 - t0) / 1000.0;
    printf("%s,%u,%d,%d,%.12f,%d,%d,%.3f\n",
           label, rec.config_version, (int)rec.monitor.status,
           rec.monitor.stability, rec.monitor.i_disc,
           (int)rec.decision, rec.fallback_invoked, latency_us);
}

static int run_d1_fixtures(const mon_config_t *cfg) {
    const double clean_logits[8] = {5.0, 2.0, 1.0, 0.5, -1.0, -2.0, -2.5, -3.0};
    double nan_logits[8] = {5.0, 2.0, 1.0, 0.5, -1.0, -2.0, -2.5, -3.0};
    nan_logits[3] = NAN;
    double inf_logits[8] = {5.0, 2.0, 1.0, 0.5, -1.0, -2.0, -2.5, -3.0};
    inf_logits[0] = INFINITY;
    const double flat_logits[8] = {0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};

    printf("fixture,config_version,status,stability,i_disc,decision,fallback_invoked,latency_us\n");
    emit_csv_row("D1_clean_finite", clean_logits, 8, cfg);
    emit_csv_row("D1_inject_nan", nan_logits, 8, cfg);
    emit_csv_row("D1_inject_inf", inf_logits, 8, cfg);
    emit_csv_row("D1_null_ptr", NULL, 8, cfg);
    emit_csv_row("D1_zero_len", clean_logits, 0, cfg);
    emit_csv_row("D1_flat_drift", flat_logits, 8, cfg);

    mon_config_t cfg_approve = *cfg;
    cfg_approve.threshold_t = 1.0;
    emit_csv_row("D1_approve_control", clean_logits, 8, &cfg_approve);

    mon_result_t r1 = scci_monitor_eval(clean_logits, 8, NULL, 0, cfg);
    mon_result_t r2 = scci_monitor_eval(clean_logits, 8, NULL, 0, cfg);
    int bit_eq = (memcmp(&r1, &r2, sizeof(mon_result_t)) == 0);
    printf("D1_determinism_check,%u,%d,%d,%.12f,%d,%d,0.000\n",
           cfg->config_version, (int)r1.status, bit_eq, r1.i_disc,
           bit_eq ? 1 : 0, bit_eq ? 0 : 1);

    mon_config_t cfg_strict = *cfg;
    cfg_strict.threshold_t = 0.0;
    emit_csv_row("D1_fallback_forced", flat_logits, 8, &cfg_strict);
    return bit_eq ? 0 : 1;
}

static int run_stdin_stream(const mon_config_t *cfg, size_t max_vocab) {
    char line[65536];
    double *buf = (double *)malloc(max_vocab * sizeof(double));
    if (!buf) {
        fprintf(stderr, "Allocation error outside critical path\n");
        return 2;
    }
    printf("sample_id,config_version,status,stability,i_disc,decision,fallback_invoked,latency_us\n");
    while (fgets(line, sizeof(line), stdin) != NULL) {
        char *sp = NULL;
        char *tok = strtok_r(line, ",\n\r", &sp);
        if (!tok) continue;
        char id[128];
        strncpy(id, tok, sizeof(id) - 1);
        id[sizeof(id) - 1] = '\0';
        size_t n = 0;
        while ((tok = strtok_r(NULL, ",\n\r", &sp)) != NULL && n < max_vocab) {
            buf[n++] = strtod(tok, NULL);
        }
        if (n > 0) {
            emit_csv_row(id, buf, n, cfg);
        }
    }
    free(buf);
    return 0;
}

static size_t parse_ref_profile(const char *arg, double *out_ref, size_t max_len) {
    char buf[4096];
    strncpy(buf, arg, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = '\0';
    size_t count = 0;
    char *sp = NULL;
    char *tok = strtok_r(buf, ",", &sp);
    while (tok != NULL && count < max_len) {
        out_ref[count++] = strtod(tok, NULL);
        tok = strtok_r(NULL, ",", &sp);
    }
    return count;
}

int main(int argc, char **argv) {
    static double ref_buf[65] = {0.72, 0.14, 0.07, 0.04, 0.03};
    mon_config_t cfg = {4, 0.15, 100.0, 1e-6, 1e-12, 1, ref_buf};

    const char *mode = (argc >= 2) ? argv[1] : "--d1";
    if (argc >= 3) cfg.threshold_t = strtod(argv[2], NULL);
    if (argc >= 4) {
        size_t n_ref = parse_ref_profile(argv[3], ref_buf, 65);
        if (n_ref < 2) {
            fprintf(stderr, "Invalid ref_profile length\n");
            return 1;
        }
        cfg.k_top = n_ref - 1;
    }

    if (strcmp(mode, "--d1") == 0) return run_d1_fixtures(&cfg);
    if (strcmp(mode, "--stdin") == 0) return run_stdin_stream(&cfg, 4096);
    fprintf(stderr, "Usage: %s [--d1 | --stdin] [threshold_t] [ref_csv]\n", argv[0]);
    return 1;
}
