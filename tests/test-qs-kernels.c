// QS2/QS3 kernels against the scalar reference: random codes and q8_0 blocks, exact integer sums expected
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
void ggml_gemv_q4_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_quantize_mat_q8_0_4x8(const float * x, void * vy, int64_t k);
void ggml_gemv_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q4_0_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef void (*gemx_t)(int, float *, size_t, const void *, const void *, int, int);
// one thread: an ffn_down-sized matrix (2048 rows x 7680), single token (gemv) and 4 tokens (gemm)
static void bench(void) {
    const int n = 7680, rows = 2048, nb = n / 32;
    const size_t bq4 = 18, bqs2 = 10, bqs3 = 14;
    uint8_t * w = malloc((size_t) rows * nb * 18); for (size_t i = 0; i < (size_t) rows * nb * 18; i++) w[i] = rand();
    for (size_t i = 0; i < (size_t) rows * nb * 18; i += 2) w[i + 1] = 0x2c;   // keep fp16 scales finite-ish
    float * x = malloc(4 * n * sizeof(float)); for (int i = 0; i < 4 * n; i++) x[i] = rand() / (float) RAND_MAX - 0.5f;
    uint8_t * q = malloc(4 * nb * 34); uint8_t * q4 = malloc(4 * nb * 34);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, q, n); ggml_quantize_mat_q8_0_4x8(x, q4, n);
    float * out = malloc(4 * rows * sizeof(float));
    const char * names[3] = { "q4_0 4x8", "qs2 4x8", "qs3 4x8" };
    gemx_t gv[3] = { ggml_gemv_q4_0_4x8_q8_0, ggml_gemv_qs2_4x8_q8_0, ggml_gemv_qs3_4x8_q8_0 };
    gemx_t gm[3] = { ggml_gemm_q4_0_4x8_q8_0, ggml_gemm_qs2_4x8_q8_0, ggml_gemm_qs3_4x8_q8_0 };
    const size_t bsz[3] = { bq4, bqs2, bqs3 };
    for (int t = 0; t < 3; t++) {
        const int it = 20; double t0 = now();
        for (int r = 0; r < it; r++) gv[t](n, out, rows, w, q, 1, rows);
        double tv = (now() - t0) / it; t0 = now();
        for (int r = 0; r < it; r++) gm[t](n, out, rows, w, q4, 4, rows);
        double tm = (now() - t0) / it;
        printf("bench %-9s gemv %.2f ms (%.2f GB/s)  gemm(4 tokens) %.2f ms\n", names[t], tv * 1e3, rows * nb * bsz[t] / tv / 1e9, tm * 1e3);
    }
    // per-row vec_dot for comparison
    const enum ggml_type ty[2] = { GGML_TYPE_QS2, GGML_TYPE_QS3 };
    for (int t = 0; t < 2; t++) {
        const size_t rs = ggml_row_size(ty[t], n); double t0 = now();
        for (int r = 0; r < 20; r++) for (int i = 0; i < rows; i++) ggml_get_type_traits_cpu(ty[t])->vec_dot(n, out + i, 0, w + i * rs, 0, q, 0, 1);
        printf("bench %-9s vec_dot %.2f ms\n", ggml_type_name(ty[t]), (now() - t0) / 20 * 1e3);
    }
}
void ggml_vec_dot_qs2_q8_0_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_vec_dot_qs3_q8_0_generic(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void ggml_repack_qs_4rows(int nbits, void * dst, const void * src, int64_t nrow, int64_t nblocks);
void ggml_quantize_mat_q8_0_4x8(const float * x, void * vy, int64_t k);
void ggml_gemv_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs2_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_qs3_4x8_q8_0(int, float *, size_t, const void *, const void *, int, int);

// interleaved (repacked) kernels against the per-row vec_dot: 8 weight rows x 4 activation rows
static int check_repacked(enum ggml_type ty, int nbits, int n) {
    const int R = 8, M = 4, nb = n / 32; int bad = 0;
    const size_t rs = ggml_row_size(ty, n), bsz = rs / nb;
    uint8_t * w = malloc(R * rs); uint8_t * wr = malloc(R * rs);
    for (size_t i = 0; i < R * rs; i++) w[i] = rand();
    for (int r = 0; r < R; r++) for (int b = 0; b < nb; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (rand() % 1000) * 1e-4f); memcpy(w + r * rs + b * bsz, &h, 2); }
    ggml_repack_qs_4rows(nbits, wr, w, R, nb);
    float * x = malloc(M * n * sizeof(float));
    for (int i = 0; i < M * n; i++) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    const size_t qr = ggml_row_size(GGML_TYPE_Q8_0, n);
    uint8_t * q = malloc(M * qr); uint8_t * q4 = malloc(M * qr);
    for (int m = 0; m < M; m++) ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + m * n, q + m * qr, n);
    ggml_quantize_mat_q8_0_4x8(x, q4, n);
    float gv[8], gm[4 * 8];
    (nbits == 2 ? ggml_gemm_qs2_4x8_q8_0 : ggml_gemm_qs3_4x8_q8_0)(n, gm, R, wr, q4, M, R);
    for (int m = 0; m < M; m++) {
        (nbits == 2 ? ggml_gemv_qs2_4x8_q8_0 : ggml_gemv_qs3_4x8_q8_0)(n, gv, 0, wr, q + m * qr, 1, R);
        for (int r = 0; r < R; r++) {
            float ref; ggml_get_type_traits_cpu(ty)->vec_dot(n, &ref, 0, w + r * rs, 0, q + m * qr, 0, 1);
            const float tol = 1e-4f * fmaxf(1.0f, fabsf(ref));
            if (fabsf(gv[r] - ref) > tol || fabsf(gm[m * R + r] - ref) > tol) {
                if (bad++ < 5) printf("%s repacked m %d r %d: gemv %.6f gemm %.6f vec_dot %.6f\n", ggml_type_name(ty), m, r, gv[r], gm[m * R + r], ref);
            }
        }
    }
    printf("%s repacked: %d values checked\n", ggml_type_name(ty), M * R);
    free(w); free(wr); free(x); free(q); free(q4);
    return bad;
}
int main(int argc, char ** argv) {
    if (argc > 1) { bench(); return 0; }
    const int n = 7680; int bad = 0; srand(1);
    for (int t = 0; t < 2; t++) {
        const enum ggml_type ty = t ? GGML_TYPE_QS3 : GGML_TYPE_QS2;
        const struct ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(ty);
        size_t xs = ggml_row_size(ty, n), ys = ggml_row_size(GGML_TYPE_Q8_0, n);
        uint8_t * x = malloc(xs); float * yf = malloc(n * sizeof(float)); void * y = malloc(ys);
        for (int r = 0; r < 200; r++) {
            for (size_t i = 0; i < xs; i++) x[i] = rand();
            size_t bsz = xs / (n / 32);
            for (int b = 0; b < n / 32; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (rand() % 1000) * 1e-4f); memcpy(x + b * bsz, &h, 2); }
            for (int i = 0; i < n; i++) yf[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(yf, y, n);
            float a = 0, b = 0;
            tr->vec_dot(n, &a, 0, x, 0, y, 0, 1);
            (t ? ggml_vec_dot_qs3_q8_0_generic : ggml_vec_dot_qs2_q8_0_generic)(n, &b, 0, x, 0, y, 0, 1);
            if (fabsf(a - b) > 1e-4f * fmaxf(1.0f, fabsf(b))) { if (bad++ < 5) printf("%s row %d: kernel %.6f reference %.6f\n", ggml_type_name(ty), r, a, b); }
        }
        printf("%s: 200 rows checked\n", ggml_type_name(ty));
    }
    for (int it = 0; it < 20; it++) { bad += check_repacked(GGML_TYPE_QS2, 2, 2048); bad += check_repacked(GGML_TYPE_QS3, 3, 7680); }
    printf(bad ? "FAILED %d\n" : "OK\n", bad);
    return bad != 0;
}
