// QS2/QS3 16-row multi-row kernels: random codes and activations, repack + quantize + kernel against the scalar
// reference built from the plain QS blocks and the plain vec_dot (integer part exact, float order differs)
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
void ggml_gemv_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs2_4x8_q8_0_rows(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs3_4x8_q8_0_rows(int, float *, size_t, const void *, const void *, int, int);
void ggml_quantize_mat_q8_0_4x8(const float * x, void * vy, int64_t k);
void ggml_repack_qs_4rows(int nbits, void * dst, const void * src, int64_t nrow, int64_t nblocks);
void ggml_repack_qs_4rows(int nbits, void * dst, const void * src, int64_t nrow, int64_t nblocks);
void ggml_repack_qs_16rows(int nbits, void * dst, const void * src, int64_t nrow, int64_t nblocks);
void ggml_qs_quantize_act(int nbits, const float * x, void * dst, int64_t n, void * scratch);
void ggml_qs16_mm(int nbits, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
void ggml_qs16_mm_generic(int nbits, int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
static int run(int nbits, int n, int rows, int nr) {
    const enum ggml_type ty = nbits == 2 ? GGML_TYPE_QS2 : GGML_TYPE_QS3;
    const int nb = n / 32; const size_t rs = ggml_row_size(ty, n), bsz = ggml_type_size(ty);
    uint8_t * w = malloc(rs * rows);
    for (size_t i = 0; i < rs * rows; i++) w[i] = rand();
    for (size_t b = 0; b < (size_t) rows * nb; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (rand() % 1000) * 1e-4f); memcpy(w + b * bsz, &h, 2); }
    uint8_t * wr = malloc(rs * rows); ggml_repack_qs_16rows(nbits, wr, w, rows, nb);
    float * x = malloc(sizeof(float) * n * nr); for (int i = 0; i < n * nr; i++) x[i] = (rand() / (float) RAND_MAX - 0.5f) * (1 + 3 * (i % 7 == 0));
    uint8_t * act = malloc((size_t) nr * nb * 40), * scr = malloc(nb * 34);
    uint8_t * q8 = malloc((size_t) nr * nb * 34);
    for (int m = 0; m < nr; m++) { ggml_qs_quantize_act(nbits, x + m * n, act + (size_t) m * nb * 40, n, scr); ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + m * n, q8 + (size_t) m * nb * 34, n); }
    float * a = malloc(sizeof(float) * rows * nr), * g = malloc(sizeof(float) * rows * nr), * ref = malloc(sizeof(float) * rows * nr);
    ggml_qs16_mm(nbits, n, a, rows, wr, act, nr, rows);
    ggml_qs16_mm_generic(nbits, n, g, rows, wr, act, nr, rows);
    for (int m = 0; m < nr; m++) for (int r = 0; r < rows; r++)
        ggml_get_type_traits_cpu(ty)->vec_dot(n, ref + m * rows + r, 0, w + r * rs, 0, q8 + (size_t) m * nb * 34, 0, 1);
    double e1 = 0, e2 = 0, mx = 0; int nan = 0;
    for (int i = 0; i < rows * nr; i++) { if (isnan(a[i]) || isnan(g[i]) || isnan(ref[i])) nan++; mx = fmax(mx, fabs(ref[i])); double s = fmax(1.0, fabs(ref[i])); e1 = fmax(e1, fabs(a[i] - ref[i]) / s); e2 = fmax(e2, fabs(g[i] - ref[i]) / s); }
    printf("  sample: kernel %.9g generic %.9g vec_dot %.9g\n", a[rows * nr / 2 + 1], g[rows * nr / 2 + 1], ref[rows * nr / 2 + 1]);
    printf("qs%d n %d rows %d nr %d: kernel vs vec_dot %.2e, generic vs vec_dot %.2e (max |ref| %.2f, %d nan)\n", nbits, n, rows, nr, e1, e2, mx, nan);
    if (nr >= 2 && nr <= 3 && rows % 4 == 0) {
        uint8_t * w4 = malloc(rs * rows); ggml_repack_qs_4rows(nbits, w4, w, rows, nb);
        (nbits == 2 ? ggml_gemm_qs2_4x8_q8_0_rows : ggml_gemm_qs3_4x8_q8_0_rows)(n, a, rows, w4, q8, nr, rows);
        double e3 = 0; for (int i = 0; i < rows * nr; i++) e3 = fmax(e3, fabs(a[i] - ref[i]) / fmax(1.0, fabs(ref[i])));
        printf("  4-row interleave, %d plain act rows: vs vec_dot %.2e\n", nr, e3); if (!(e3 < 2e-4)) { free(w4); return 1; } free(w4);
    }
    free(w); free(wr); free(x); free(act); free(scr); free(q8); free(a); free(g); free(ref);
    return !(e1 < 2e-4 && e2 < 2e-4 && !nan && mx > 0);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
// single thread, one ffn-sized matrix (K 2048, 7680 rows): old 4-row kernels (gemv per row, gemm for 4) vs the 16-row kernel
static void bench(void) {
    const int n = 2048, rows = 7680, nb = n / 32;
    for (int nbits = 2; nbits <= 3; nbits++) {
        const size_t bsz = nbits == 2 ? 10 : 14;
        uint8_t * w = malloc((size_t) rows * nb * bsz); for (size_t i = 0; i < (size_t) rows * nb * bsz; i++) w[i] = rand();
        for (size_t b = 0; b < (size_t) rows * nb; b++) { w[b * bsz] = 0x66; w[b * bsz + 1] = 0x2c; }
        uint8_t * w4 = malloc((size_t) rows * nb * bsz), * w16 = malloc((size_t) rows * nb * bsz);
        ggml_repack_qs_4rows(nbits, w4, w, rows, nb); ggml_repack_qs_16rows(nbits, w16, w, rows, nb);
        float * x = malloc(8 * n * sizeof(float)); for (int i = 0; i < 8 * n; i++) x[i] = rand() / (float) RAND_MAX - 0.5f;
        uint8_t * q = malloc(8 * nb * 34), * q4 = malloc(8 * nb * 34), * act = malloc(8 * nb * 40), * scr = malloc(nb * 34);
        for (int m = 0; m < 8; m++) { ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + m * n, q + m * nb * 34, n); ggml_qs_quantize_act(nbits, x + m * n, act + m * nb * 40, n, scr); }
        ggml_quantize_mat_q8_0_4x8(x, q4, n); ggml_quantize_mat_q8_0_4x8(x + 4 * n, q4 + 4 * nb * 34, n);
        float * out = malloc(8 * rows * sizeof(float));
        for (int nr = 1; nr <= 8; nr++) {
            const int it = 5; double t0 = now();
            for (int r = 0; r < it; r++) {
                int m = 0;
                for (; m + 4 <= nr; m += 4) (nbits == 2 ? ggml_gemm_qs2_4x8_q8_0 : ggml_gemm_qs3_4x8_q8_0)(n, out + m * rows, rows, w4, q4 + (m / 4) * 4 * nb * 34, 4, rows);
                if (nr - m >= 2) { (nbits == 2 ? ggml_gemm_qs2_4x8_q8_0_rows : ggml_gemm_qs3_4x8_q8_0_rows)(n, out + m * rows, rows, w4, q + m * nb * 34, nr - m, rows); m = nr; }
                for (; m < nr; m++) (nbits == 2 ? ggml_gemv_qs2_4x8_q8_0 : ggml_gemv_qs3_4x8_q8_0)(n, out + m * rows, rows, w4, q + m * nb * 34, 1, rows);
            }
            const double told = (now() - t0) / it; t0 = now();
            for (int r = 0; r < it; r++) ggml_qs16_mm(nbits, n, out, rows, w16, act, nr, rows);
            const double tnew = (now() - t0) / it;
            printf("bench qs%d %d rows x %d, %d act rows: old 4-row %.2f ms  new 16-row %.2f ms  (%.2fx)\n", nbits, rows, n, nr, told * 1e3, tnew * 1e3, told / tnew);
        }
        free(w); free(w4); free(w16); free(x); free(q); free(q4); free(act); free(scr); free(out);
    }
}
int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc > 1) { bench(); return 0; }
    int bad = 0; srand(5);
    for (int nbits = 2; nbits <= 3; nbits++) for (int nr = 1; nr <= 9; nr++) bad += run(nbits, 96, 32, nr);
    bad += run(2, 2048, 64, 4); bad += run(3, 2048, 64, 3); bad += run(2, 7680, 48, 2); bad += run(3, 7680, 16, 8);
    printf(bad ? "FAILED\n" : "OK\n"); return bad != 0;
}
