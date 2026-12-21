// QS2/QS3 T-MAC lookup-table kernels: repack + q8_0 tables + matmul against the plain vec_dot, the table-math scalar
// reference, byte-exact table construction (NEON vs generic), tile-range splitting, extreme values (int16 headroom)
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
void ggml_repack_qs_tmac(int nbits, void * dst, const void * src, int64_t nrow, int64_t nblocks);
void ggml_repack_qs_4rows(int nbits, void * dst, const void * src, int64_t nrow, int64_t nblocks);
void ggml_qs_tmac_tables(const void * q8, int64_t nblk, uint8_t * tab, float * sc);
void ggml_qs_tmac_tables_generic(const void * q8, int64_t nblk, uint8_t * tab, float * sc);
void ggml_qs_tmac_mm(int nbits, int64_t nb, int64_t nt, int64_t t0, int64_t t1, float * s, size_t bs, const void * vx, const void * tab, const float * sc, int nr);
void ggml_qs_tmac_mm_generic(int nbits, int64_t nb, int64_t nt, int64_t t0, int64_t t1, float * s, size_t bs, const void * vx, const void * tab, const float * sc, int nr);
void ggml_qs_tmac_tables_i8(const void * q8, int64_t nblk, int8_t * tab, float * sc);
void ggml_qs_tmac_tables_i8_generic(const void * q8, int64_t nblk, int8_t * tab, float * sc);
void ggml_qs_tmac_mm_i8(int nbits, int64_t nb, int64_t nt, int64_t t0, int64_t t1, float * s, size_t bs, const void * vx, const int8_t * tab, const float * sc, int nr);
void ggml_qs_tmac_mm_i8_generic(int nbits, int64_t nb, int64_t nt, int64_t t0, int64_t t1, float * s, size_t bs, const void * vx, const int8_t * tab, const float * sc, int nr);
void ggml_gemv_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);

// mode: 0 random, 1 act = +1 const & weights all-ones bits, 2 act = -1 const & weights all-ones, 3 act +1 & weights zero, 4 all zero act
static int run(int nbits, int n, int rows, int nr, int mode) {
    const enum ggml_type ty = nbits == 2 ? GGML_TYPE_QS2 : GGML_TYPE_QS3;
    const int nb = n / 32, nt = rows / 16; const size_t rs = ggml_row_size(ty, n), bsz = ggml_type_size(ty);
    uint8_t * w = malloc(rs * rows);
    for (size_t i = 0; i < rs * rows; i++) w[i] = mode == 1 || mode == 2 ? 0xff : mode == 3 ? 0 : rand();
    for (size_t b = 0; b < (size_t) rows * nb; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (rand() % 1000) * 1e-4f); memcpy(w + b * bsz, &h, 2); }
    uint8_t * wr = malloc(rs * rows); ggml_repack_qs_tmac(nbits, wr, w, rows, nb);
    float * x = malloc(sizeof(float) * n * nr);
    for (int i = 0; i < n * nr; i++) x[i] = mode == 1 || mode == 3 ? 1.0f : mode == 2 ? -1.0f : mode == 4 ? 0.0f : (rand() / (float) RAND_MAX - 0.5f) * (1 + 3 * (i % 7 == 0));
    uint8_t * q8 = malloc((size_t) nr * nb * 34), * tab = malloc((size_t) nr * nb * 256), * tabg = malloc((size_t) nr * nb * 256);
    float * sc = malloc(sizeof(float) * nr * nb), * scg = malloc(sizeof(float) * nr * nb);
    for (int m = 0; m < nr; m++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + (size_t) m * n, q8 + (size_t) m * nb * 34, n);
    ggml_qs_tmac_tables(q8, (int64_t) nr * nb, tab, sc); ggml_qs_tmac_tables_generic(q8, (int64_t) nr * nb, tabg, scg);
    const int tab_ok = !memcmp(tab, tabg, (size_t) nr * nb * 256) && !memcmp(sc, scg, sizeof(float) * nr * nb);
    float * a = malloc(sizeof(float) * rows * nr), * g = malloc(sizeof(float) * rows * nr), * ref = malloc(sizeof(float) * rows * nr), * sp = malloc(sizeof(float) * rows * nr);
    memset(a, 0xff, sizeof(float) * rows * nr); memset(sp, 0xff, sizeof(float) * rows * nr);
    ggml_qs_tmac_mm(nbits, nb, nt, 0, nt, a, rows, wr, tab, sc, nr);
    ggml_qs_tmac_mm_generic(nbits, nb, nt, 0, nt, g, rows, wr, tabg, scg, nr);
    const int k = nt / 3;   // tile-range split (the multi-thread dispatch does this)
    ggml_qs_tmac_mm(nbits, nb, nt, 0, k, sp, rows, wr, tab, sc, nr); ggml_qs_tmac_mm(nbits, nb, nt, k, nt, sp, rows, wr, tab, sc, nr);
    for (int m = 0; m < nr; m++) for (int r = 0; r < rows; r++)
        ggml_get_type_traits_cpu(ty)->vec_dot(n, ref + m * rows + r, 0, w + r * rs, 0, q8 + (size_t) m * nb * 34, 0, 1);
    double e1 = 0, e2 = 0, mx = 0; int nan = 0;
    for (int i = 0; i < rows * nr; i++) { if (isnan(a[i]) || isnan(g[i]) || isnan(ref[i])) nan++; mx = fmax(mx, fabs(ref[i])); double s = fmax(1.0, fabs(ref[i])); e1 = fmax(e1, fabs(a[i] - ref[i]) / s); e2 = fmax(e2, fabs(g[i] - ref[i]) / s); }
    const int split_ok = !memcmp(a, sp, sizeof(float) * rows * nr);
    printf("qs%d n %d rows %d nr %d mode %d: tmac vs vec_dot %.2e, table-math ref vs vec_dot %.2e, tables NEON==generic %d, split==whole %d (max |ref| %.2f, %d nan)\n",
           nbits, n, rows, nr, mode, e1, e2, tab_ok, split_ok, mx, nan);
    free(w); free(wr); free(x); free(q8); free(tab); free(tabg); free(sc); free(scg); free(a); free(g); free(ref); free(sp);
    return !(e1 < 2e-5 && e2 < 2e-5 && !nan && tab_ok && split_ok && (mx > 0 || mode == 3 || mode == 4));
}


// ---- int8-table variant. Checks: independent table definition (round(T / 4) ties to even, |t| <= 127), NEON == scalar reference bit for bit
// (tables, scales and matmul output; tile-range split too), accuracy vs vec_dot (reported; bound = sanity only)
static int run_i8(int nbits, int n, int rows, int nr, int mode) {
    const enum ggml_type ty = nbits == 2 ? GGML_TYPE_QS2 : GGML_TYPE_QS3;
    const int nb = n / 32, nt = rows / 16; const size_t rs = ggml_row_size(ty, n), bsz = ggml_type_size(ty);
    uint8_t * w = malloc(rs * rows);
    for (size_t i = 0; i < rs * rows; i++) w[i] = mode == 1 || mode == 2 ? 0xff : mode == 3 ? 0 : rand();
    for (size_t b = 0; b < (size_t) rows * nb; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (rand() % 1000) * 1e-4f); memcpy(w + b * bsz, &h, 2); }
    uint8_t * wr = malloc(rs * rows); ggml_repack_qs_tmac(nbits, wr, w, rows, nb);
    float * x = malloc(sizeof(float) * n * nr);
    for (int i = 0; i < n * nr; i++) x[i] = mode == 1 || mode == 3 ? 1.0f : mode == 2 ? -1.0f : mode == 4 ? 0.0f : (rand() / (float) RAND_MAX - 0.5f) * (1 + 3 * (i % 7 == 0));
    uint8_t * q8 = malloc((size_t) nr * nb * 34); int8_t * tab = malloc((size_t) nr * nb * 128), * tabg = malloc((size_t) nr * nb * 128);
    float * sc = malloc(sizeof(float) * nr * nb), * scg = malloc(sizeof(float) * nr * nb);
    for (int m = 0; m < nr; m++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + (size_t) m * n, q8 + (size_t) m * nb * 34, n);
    ggml_qs_tmac_tables_i8(q8, (int64_t) nr * nb, tab, sc); ggml_qs_tmac_tables_i8_generic(q8, (int64_t) nr * nb, tabg, scg);
    int tab_ok = !memcmp(tab, tabg, (size_t) nr * nb * 128) && !memcmp(sc, scg, sizeof(float) * nr * nb), def_ok = 1, tmax = 0;
    for (int b = 0; b < nr * nb; b++) {   // table definition, written independently of the implementation
        const int8_t * xq = (const int8_t *) (q8 + (size_t) b * 34 + 2);
        for (int g = 0; g < 8; g++) for (int idx = 0; idx < 16; idx++) {
            int T = 0; for (int e = 0; e < 4; e++) T += (idx >> e & 1) ? xq[4 * g + e] : -xq[4 * g + e];
            const int want = (int) lrint(T / 4.0);   // ties to even (default rounding mode)
            const int got = tab[(size_t) b * 128 + g * 16 + idx]; if (got != want || got < -127) def_ok = 0; if (abs(got) > tmax) tmax = abs(got);
        }
    }
    float * a = malloc(sizeof(float) * rows * nr), * g = malloc(sizeof(float) * rows * nr), * ref = malloc(sizeof(float) * rows * nr), * sp = malloc(sizeof(float) * rows * nr);
    memset(a, 0xff, sizeof(float) * rows * nr); memset(g, 0xff, sizeof(float) * rows * nr); memset(sp, 0xff, sizeof(float) * rows * nr);
    ggml_qs_tmac_mm_i8(nbits, nb, nt, 0, nt, a, rows, wr, tab, sc, nr);
    ggml_qs_tmac_mm_i8_generic(nbits, nb, nt, 0, nt, g, rows, wr, tabg, scg, nr);
    const int k = nt / 3;
    ggml_qs_tmac_mm_i8(nbits, nb, nt, 0, k, sp, rows, wr, tab, sc, nr); ggml_qs_tmac_mm_i8(nbits, nb, nt, k, nt, sp, rows, wr, tab, sc, nr);
    for (int m = 0; m < nr; m++) for (int r = 0; r < rows; r++)
        ggml_get_type_traits_cpu(ty)->vec_dot(n, ref + m * rows + r, 0, w + r * rs, 0, q8 + (size_t) m * nb * 34, 0, 1);
    double se = 0, ss = 0, mx = 0, emax = 0; int nan = 0;
    for (int i = 0; i < rows * nr; i++) { if (isnan(a[i]) || isnan(ref[i])) nan++; ss += (double) ref[i] * ref[i]; se += (double) (a[i] - ref[i]) * (a[i] - ref[i]); emax = fmax(emax, fabs(a[i] - ref[i])); mx = fmax(mx, fabs(ref[i])); }
    const double rms = sqrt(ss / (rows * nr)), rel = ss > 0 ? sqrt(se / ss) : 0, maxrms = rms > 0 ? emax / rms : 0;
    const int bit_ok = !memcmp(a, g, sizeof(float) * rows * nr), split_ok = !memcmp(a, sp, sizeof(float) * rows * nr);
    printf("i8 qs%d n %d rows %d nr %d mode %d: NEON==scalar tables %d, def %d (max|t| %d), NEON==scalar matmul %d, split==whole %d; vs vec_dot rel-rms %.2e max|e|/rms %.2e (%d nan)\n",
           nbits, n, rows, nr, mode, tab_ok, def_ok, tmax, bit_ok, split_ok, rel, maxrms, nan);
    free(w); free(wr); free(x); free(q8); free(tab); free(tabg); free(sc); free(scg); free(a); free(g); free(ref); free(sp);
    return !(tab_ok && def_ok && bit_ok && split_ok && !nan && tmax <= 127 && (mode >= 3 || rel < 0.08) && maxrms < 0.5);
}

// fixed-input digest: deterministic inputs (own LCG, no libc rand, q8 blocks built directly), FNV-1a over tables, scales and outputs of the
// scalar-reference path and of the active path; the same digest from an x86 build and an aarch64 NEON build proves bit identity
static uint32_t lcg = 1;
static uint32_t lr(void) { lcg = lcg * 1664525u + 1013904223u; return lcg >> 8; }
static uint64_t fnv(uint64_t h, const void * p, size_t n) { const uint8_t * b = p; for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; } return h; }
static int digest(void) {
    uint64_t h = 1469598103934665603ull; int bad = 0;
    for (int nbits = 2; nbits <= 3; nbits++) {
        const int n = 2048 + 96, rows = 64, nr = 4, nb = n / 32, nt = rows / 16;   // 67 blocks: 4 chunks + a partial chunk
        const size_t bsz = nbits == 2 ? 10 : 14;
        uint8_t * w = malloc((size_t) rows * nb * bsz); for (size_t i = 0; i < (size_t) rows * nb * bsz; i++) w[i] = lr();
        for (size_t b = 0; b < (size_t) rows * nb; b++) { const ggml_fp16_t d = ggml_fp32_to_fp16(0.01f + (lr() % 1000) * 1e-4f); memcpy(w + b * bsz, &d, 2); }
        uint8_t * wr = malloc((size_t) rows * nb * bsz); ggml_repack_qs_tmac(nbits, wr, w, rows, nb);
        uint8_t * q8 = malloc((size_t) nr * nb * 34);
        for (int b = 0; b < nr * nb; b++) { const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + (lr() % 500) * 1e-5f); memcpy(q8 + b * 34, &d, 2);
            for (int j = 0; j < 32; j++) { int v = (int) (lr() % 255) - 127; if (b % 5 == 0) v = (v < 0) ? -127 : 127; q8[b * 34 + 2 + j] = (uint8_t) (int8_t) v; } }
        for (int nrr = 1; nrr <= nr; nrr++) {
            int8_t * tab = malloc((size_t) nrr * nb * 128); float * sc = malloc(sizeof(float) * nrr * nb);
            float * o = malloc(sizeof(float) * rows * nrr), * og = malloc(sizeof(float) * rows * nrr);
            ggml_qs_tmac_tables_i8(q8, (int64_t) nrr * nb, tab, sc);
            ggml_qs_tmac_mm_i8(nbits, nb, nt, 0, nt, o, rows, wr, tab, sc, nrr);
            ggml_qs_tmac_mm_i8_generic(nbits, nb, nt, 0, nt, og, rows, wr, tab, sc, nrr);
            if (memcmp(o, og, sizeof(float) * rows * nrr)) bad++;
            h = fnv(h, tab, (size_t) nrr * nb * 128); h = fnv(h, sc, sizeof(float) * nrr * nb); h = fnv(h, og, sizeof(float) * rows * nrr);
            free(tab); free(sc); free(o); free(og);
        }
        free(w); free(wr); free(q8);
    }
    printf("digest %016llx (active path != scalar reference: %d)\n", (unsigned long long) h, bad);
    return bad != 0;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// K 2048 x 7680 rows (the QS2/QS3 FFN shape), 1..4 act rows, N threads (tile ranges, as the backend splits them):
// old = the 4-row interleave kernels as dispatched (gemv per row for 1 row, 2/3-row gemm, 4-row gemm; incl. the 4x8 q8 quantize),
// exact / i8 = T-MAC (table build for the act rows + matmul; the build is single-threaded here, the backend splits it over threads)
void ggml_gemm_qs2_4x8_q8_0_rows(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs3_4x8_q8_0_rows(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_quantize_mat_q8_0_4x8(const float * x, void * vy, int64_t k);
#include <pthread.h>
typedef struct { int kind, nbits, n, rows, nr, nb, nt, t0, t1; const void * w; const void * q; const void * q4; const void * tab; const float * sc; float * out; } bjob;
static void * bmain(void * p) {
    bjob * j = p; const int cols = 16 * (j->t1 - j->t0);
    if (j->kind == 0) {
        const uint8_t * w = (const uint8_t *) j->w + (size_t) 16 * j->t0 * (j->n / 32) * (j->nbits == 2 ? 10 : 14);
        float * o = j->out + 16 * j->t0; const size_t qb = (size_t) j->nb * 34;
        if (j->nr == 1) (j->nbits == 2 ? ggml_gemv_qs2_4x8_q8_0 : ggml_gemv_qs3_4x8_q8_0)(j->n, o, j->rows, w, j->q, 1, cols);
        else if (j->nr == 4) (j->nbits == 2 ? ggml_gemm_qs2_4x8_q8_0 : ggml_gemm_qs3_4x8_q8_0)(j->n, o, j->rows, w, j->q4, 4, cols);
        else (j->nbits == 2 ? ggml_gemm_qs2_4x8_q8_0_rows : ggml_gemm_qs3_4x8_q8_0_rows)(j->n, o, j->rows, w, j->q, j->nr, cols);
        (void) qb;
    } else if (j->kind == 1) ggml_qs_tmac_mm(j->nbits, j->nb, j->nt, j->t0, j->t1, j->out, j->rows, j->w, j->tab, j->sc, j->nr);
    else ggml_qs_tmac_mm_i8(j->nbits, j->nb, j->nt, j->t0, j->t1, j->out, j->rows, j->w, j->tab, j->sc, j->nr);
    return NULL;
}
static void brun(bjob * base, int nth) {
    bjob jb[32]; pthread_t th[32]; if (nth > 32) nth = 32;
    for (int i = 0; i < nth; i++) { jb[i] = *base; jb[i].t0 = base->nt * i / nth; jb[i].t1 = base->nt * (i + 1) / nth; }
    for (int i = 1; i < nth; i++) pthread_create(&th[i], NULL, bmain, &jb[i]);
    bmain(&jb[0]);
    for (int i = 1; i < nth; i++) pthread_join(th[i], NULL);
}
static void bench(int nth) {
    const int n = 2048, rows = 7680, nb = n / 32, nt = rows / 16; const char * e = getenv("TMAC_ITERS"); const int it = e ? atoi(e) : 20;
    printf("bench %d rows x K %d, %d thread(s), %d iters, best-of ms (matmul only | + table build for the act rows)\n", rows, n, nth, it);
    for (int nbits = 2; nbits <= 3; nbits++) {
        const size_t bsz = nbits == 2 ? 10 : 14;
        uint8_t * w = malloc((size_t) rows * nb * bsz); for (size_t i = 0; i < (size_t) rows * nb * bsz; i++) w[i] = rand();
        for (size_t b = 0; b < (size_t) rows * nb; b++) { w[b * bsz] = 0x66; w[b * bsz + 1] = 0x2c; }
        uint8_t * w4 = malloc((size_t) rows * nb * bsz), * wt = malloc((size_t) rows * nb * bsz);
        ggml_repack_qs_4rows(nbits, w4, w, rows, nb); ggml_repack_qs_tmac(nbits, wt, w, rows, nb);
        float * x = malloc(4 * n * sizeof(float)); for (int i = 0; i < 4 * n; i++) x[i] = rand() / (float) RAND_MAX - 0.5f;
        uint8_t * q = malloc(4 * nb * 34), * q4 = malloc(4 * nb * 136), * tab = malloc(4 * nb * 256); int8_t * tab8 = malloc(4 * nb * 128);
        float * sc = malloc(4 * nb * 4), * out = malloc(4 * rows * sizeof(float));
        for (int m = 0; m < 4; m++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + m * n, q + m * nb * 34, n);
        ggml_quantize_mat_q8_0_4x8(x, q4, n);
        for (int nr = 1; nr <= 4; nr++) {
            double best[3] = { 1e9, 1e9, 1e9 }, btab[3] = { 0, 0, 0 };
            ggml_qs_tmac_tables(q, (int64_t) nr * nb, tab, sc); float * sc8 = malloc(4 * nb * 4); ggml_qs_tmac_tables_i8(q, (int64_t) nr * nb, tab8, sc8);
            for (int k = 0; k < 3; k++) {
                bjob j = { k, nbits, n, rows, nr, nb, nt, 0, nt, k == 0 ? (void *) w4 : (void *) wt, q, q4, k == 2 ? (void *) tab8 : (void *) tab, k == 2 ? sc8 : sc, out };
                for (int r = -2; r < it; r++) { const double t0 = now(); brun(&j, nth); const double d = now() - t0; if (r >= 0 && d < best[k]) best[k] = d; }
                double tb = 1e9;
                for (int r = 0; r < it; r++) { const double t0 = now();
                    if (k == 0) { if (nr == 4) ggml_quantize_mat_q8_0_4x8(x, q4, n); else for (int m = 0; m < nr; m++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + m * n, q + m * nb * 34, n); }
                    else if (k == 1) ggml_qs_tmac_tables(q, (int64_t) nr * nb, tab, sc); else ggml_qs_tmac_tables_i8(q, (int64_t) nr * nb, tab8, sc8);
                    const double d = now() - t0; if (d < tb) tb = d; }
                btab[k] = tb;
            }
            printf("qs%d act rows %d: old %.2f | %.2f   exact %.2f | %.2f   i8 %.2f | %.2f   (i8 / old %.2f, i8 / exact %.2f)\n", nbits, nr,
                   best[0] * 1e3, (best[0] + btab[0]) * 1e3, best[1] * 1e3, (best[1] + btab[1]) * 1e3, best[2] * 1e3, (best[2] + btab[2]) * 1e3,
                   (best[2] + btab[2]) / (best[0] + btab[0]), (best[2] + btab[2]) / (best[1] + btab[1]));
            fflush(stdout); free(sc8);
        }
        free(w); free(w4); free(wt); free(x); free(q); free(q4); free(tab); free(tab8); free(sc); free(out);
    }
}
int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc > 1 && !strcmp(argv[1], "digest")) return digest();
    if (argc > 1 && !strcmp(argv[1], "bench")) { bench(argc > 2 ? atoi(argv[2]) : 1); return 0; }
    int bad = 0; srand(11);
    for (int nbits = 2; nbits <= 3; nbits++) {
        for (int nr = 1; nr <= 9; nr++) { bad += run(nbits, 96, 48, nr, 0); bad += run(nbits, 640, 32, nr, 0); }
        bad += run(nbits, 2048, 64, 4, 0); bad += run(nbits, 2048, 64, 3, 0); bad += run(nbits, 7680, 48, 2, 0); bad += run(nbits, 7680, 32, 7, 0); bad += run(nbits, 7680, 16, 1, 0);
        for (int mode = 1; mode <= 4; mode++) for (int nr = 1; nr <= 4; nr += 3) bad += run(nbits, 7680, 32, nr, mode);
    }
    for (int nbits = 2; nbits <= 3; nbits++) {
        for (int nr = 1; nr <= 9; nr++) { bad += run_i8(nbits, 96, 48, nr, 0); bad += run_i8(nbits, 640, 32, nr, 0); }
        bad += run_i8(nbits, 2048, 64, 4, 0); bad += run_i8(nbits, 2048, 64, 3, 0); bad += run_i8(nbits, 7680, 48, 2, 0); bad += run_i8(nbits, 7680, 32, 7, 0); bad += run_i8(nbits, 7680, 16, 1, 0);
        bad += run_i8(nbits, 7680, 64, 4, 0); bad += run_i8(nbits, 2048, 7680, 4, 0);
        for (int mode = 1; mode <= 4; mode++) for (int nr = 1; nr <= 4; nr += 3) bad += run_i8(nbits, 7680, 32, nr, mode);
    }
    bad += digest();
    printf(bad ? "FAILED\n" : "OK\n"); return bad != 0;
}
