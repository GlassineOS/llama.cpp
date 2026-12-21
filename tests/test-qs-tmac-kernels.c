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

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// single thread, K 2048 x 7680 rows: old 4-row kernels (gemv per row) vs T-MAC (tables for nr rows + matmul), 1 and 4 act rows
static void bench(void) {
    const int n = 2048, rows = 7680, nb = n / 32, nt = rows / 16;
    for (int nbits = 2; nbits <= 3; nbits++) {
        const size_t bsz = nbits == 2 ? 10 : 14;
        uint8_t * w = malloc((size_t) rows * nb * bsz); for (size_t i = 0; i < (size_t) rows * nb * bsz; i++) w[i] = rand();
        for (size_t b = 0; b < (size_t) rows * nb; b++) { w[b * bsz] = 0x66; w[b * bsz + 1] = 0x2c; }
        uint8_t * w4 = malloc((size_t) rows * nb * bsz), * wt = malloc((size_t) rows * nb * bsz);
        ggml_repack_qs_4rows(nbits, w4, w, rows, nb); ggml_repack_qs_tmac(nbits, wt, w, rows, nb);
        float * x = malloc(4 * n * sizeof(float)); for (int i = 0; i < 4 * n; i++) x[i] = rand() / (float) RAND_MAX - 0.5f;
        uint8_t * q = malloc(4 * nb * 34), * tab = malloc(4 * nb * 256); float * sc = malloc(4 * nb * 4), * out = malloc(4 * rows * sizeof(float));
        for (int m = 0; m < 4; m++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + m * n, q + m * nb * 34, n);
        for (int nr = 1; nr <= 4; nr++) {
            const int it = 5; double t0 = now();
            for (int r = 0; r < it; r++) for (int m = 0; m < nr; m++) (nbits == 2 ? ggml_gemv_qs2_4x8_q8_0 : ggml_gemv_qs3_4x8_q8_0)(n, out + m * rows, rows, w4, q + m * nb * 34, 1, rows);
            const double told = (now() - t0) / it; t0 = now();
            for (int r = 0; r < it; r++) ggml_qs_tmac_tables(q, (int64_t) nr * nb, tab, sc);
            const double ttab = (now() - t0) / it; t0 = now();
            for (int r = 0; r < it; r++) ggml_qs_tmac_mm(nbits, nb, nt, 0, nt, out, rows, wt, tab, sc, nr);
            const double tmm = (now() - t0) / it;
            printf("bench qs%d %d rows x %d, %d act rows: old gemv x%d %.2f ms | tmac tables %.3f ms + matmul %.2f ms\n", nbits, rows, n, nr, nr, told * 1e3, ttab * 1e3, tmm * 1e3);
        }
        free(w); free(w4); free(wt); free(x); free(q); free(tab); free(sc); free(out);
    }
}
int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc > 1) { bench(); return 0; }
    int bad = 0; srand(11);
    for (int nbits = 2; nbits <= 3; nbits++) {
        for (int nr = 1; nr <= 9; nr++) { bad += run(nbits, 96, 48, nr, 0); bad += run(nbits, 640, 32, nr, 0); }
        bad += run(nbits, 2048, 64, 4, 0); bad += run(nbits, 2048, 64, 3, 0); bad += run(nbits, 7680, 48, 2, 0); bad += run(nbits, 7680, 32, 7, 0); bad += run(nbits, 7680, 16, 1, 0);
        for (int mode = 1; mode <= 4; mode++) for (int nr = 1; nr <= 4; nr += 3) bad += run(nbits, 7680, 32, nr, mode);
    }
    printf(bad ? "FAILED\n" : "OK\n"); return bad != 0;
}
