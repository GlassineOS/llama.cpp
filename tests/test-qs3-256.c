// QS3_256: table kernels against vec_dot (accuracy), against the scalar reference (bit for bit), tile-range splitting, extreme inputs,
// and a fixed-input digest that must be the same from an x86 (scalar) and an aarch64 (NEON) build
#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void ggml_repack_qs3_256(void * dst, const void * src, int64_t nrow, int64_t ng);
void ggml_qs3_256_tables(const float * x, int64_t ng, int8_t * tab, float * sc);
void ggml_qs3_256_tables_generic(const float * x, int64_t ng, int8_t * tab, float * sc);
void ggml_qs3_256_mm(int64_t ng, int64_t nt, int64_t t0, int64_t t1, float * s, size_t bs, const uint8_t * w, const int8_t * tab, const float * sc, int nr);
void ggml_qs3_256_mm_generic(int64_t ng, int64_t nt, int64_t t0, int64_t t1, float * s, size_t bs, const uint8_t * w, const int8_t * tab, const float * sc, int nr);
static uint32_t lcg = 1;
static uint32_t lr(void) { lcg = lcg * 1664525u + 1013904223u; return lcg >> 8; }
static uint64_t H = 1469598103934665603ull;
static void fnv(const void * p, size_t n) { const uint8_t * b = p; for (size_t i = 0; i < n; i++) { H ^= b[i]; H *= 1099511628211ull; } }
// mode 0 random, 1 largest sums (all codes 7, x = 1), 2 the same negative, 3 codes 0, 4 zero activations, 5 one large value per group
static int run(int n, int rows, int nr, int mode) {
    const enum ggml_type ty = GGML_TYPE_QS3_256; const int ng = n / 256, nt = rows / 16; const size_t rs = ggml_row_size(ty, n), N = (size_t) rows * nr;
    uint8_t * w = malloc(rs * rows), * wr = malloc(rs * rows); float * x = malloc(sizeof(float) * n * nr);
    for (size_t i = 0; i < rs * rows; i++) w[i] = mode == 1 || mode == 2 ? 0xff : mode == 3 ? 0 : lr();
    for (size_t b = 0; b < (size_t) rows * ng; b++) { const ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (lr() % 1000) * 1e-4f); memcpy(w + b * 98, &h, 2); }
    for (int i = 0; i < n * nr; i++) x[i] = mode == 1 || mode == 3 ? 1.0f : mode == 2 ? -1.0f : mode == 4 ? 0.0f : mode == 5 && i % 256 == 77 ? 6.0f : ((int) (lr() % 65537) - 32768) / 32768.0f;
    ggml_repack_qs3_256(wr, w, rows, ng);
    int8_t * tab = malloc((size_t) nr * ng * 1024), * tabg = malloc((size_t) nr * ng * 1024); float * sc = malloc(sizeof(float) * nr * ng), * scg = malloc(sizeof(float) * nr * ng);
    ggml_qs3_256_tables(x, (int64_t) nr * ng, tab, sc); ggml_qs3_256_tables_generic(x, (int64_t) nr * ng, tabg, scg);
    const int tok = !memcmp(tab, tabg, (size_t) nr * ng * 1024) && !memcmp(sc, scg, sizeof(float) * nr * ng);
    float * a = malloc(4 * N), * g = malloc(4 * N), * sp = malloc(4 * N), * ref = malloc(4 * N); memset(a, 0xff, 4 * N); memset(sp, 0xff, 4 * N);
    ggml_qs3_256_mm(ng, nt, 0, nt, a, rows, wr, tab, sc, nr); ggml_qs3_256_mm_generic(ng, nt, 0, nt, g, rows, wr, tabg, scg, nr);
    for (int k = 0; k < 3; k++) ggml_qs3_256_mm(ng, nt, nt * k / 3, nt * (k + 1) / 3, sp, rows, wr, tab, sc, nr);
    const int bit = !memcmp(a, g, 4 * N), split = !memcmp(a, sp, 4 * N);
    uint8_t * q8 = malloc((size_t) n / 32 * 34); double se = 0, ss = 0, sd = 0; int nan = 0; float * wf = malloc(sizeof(float) * n);
    for (int m = 0; m < nr; m++) { ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x + (size_t) m * n, q8, n);
        for (int r = 0; r < rows; r++) { const size_t i = (size_t) m * rows + r; ggml_get_type_traits_cpu(ty)->vec_dot(n, ref + i, 0, w + r * rs, 0, q8, 0, 1);
            ggml_get_type_traits(ty)->to_float(w + r * rs, wf, n); double e = 0; for (int j = 0; j < n; j++) e += (double) wf[j] * x[(size_t) m * n + j];   // float product
            nan += isnan(a[i]) || isnan(ref[i]); ss += e * e; se += (a[i] - e) * (a[i] - e); sd += (ref[i] - e) * (ref[i] - e); } }
    const double rel = ss > 0 ? sqrt(se / ss) : 0, reld = ss > 0 ? sqrt(sd / ss) : 0;
    fnv(tab, (size_t) nr * ng * 1024); fnv(sc, sizeof(float) * nr * ng); fnv(a, 4 * N);
    // mode 5 (peak/rms about 9; real activations stay below 5.5 after the rotation) costs precision by design: one scale per 256
    const int ok = tok && bit && split && !nan && rel < (mode == 5 ? 0.10 : 0.06) && reld < 0.02;
    printf("%s n %d rows %d nr %d mode %d: tables %d matmul %d split %d; rel rms error tables %.2e vec_dot %.2e\n", ok ? "ok  " : "FAIL", n, rows, nr, mode, tok, bit, split, rel, reld);
    free(w); free(wr); free(x); free(tab); free(tabg); free(sc); free(scg); free(a); free(g); free(sp); free(ref); free(q8); free(wf); return !ok;
}
int main(void) {
    ggml_cpu_init(); int bad = 0; const int R[] = { 1, 2, 3, 4, 5, 7, 8, 9 };
    for (int i = 0; i < 8; i++) { bad += run(2048, 64, R[i], 0); bad += run(7680, 48, R[i], 0); bad += run(256, 16, R[i], 0); bad += run(768, 32, R[i], 5); }
    for (int m = 1; m < 5; m++) { bad += run(2048, 32, 4, m); bad += run(7680, 16, 1, m); }
    printf("digest %016llx\n%s\n", (unsigned long long) H, bad ? "FAILED" : "OK"); return bad != 0;
}
