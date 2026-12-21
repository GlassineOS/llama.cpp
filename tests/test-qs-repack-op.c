// one MUL_MAT through the real CPU backend: QS weights in the CPU_REPACK buffer vs a plain CPU buffer
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int run(enum ggml_type ty, int K, int N, int T) {
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    ggml_backend_dev_get_extra_bufts_t gx = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t rb = NULL;
    for (ggml_backend_buffer_type_t * p = gx(dev); p && *p; p++) if (strstr(ggml_backend_buft_name(*p), "REPACK")) rb = *p;
    if (!rb) { printf("no repack buft\n"); return 1; }
    struct ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    struct ggml_context * cw = ggml_init(ip), * cp = ggml_init(ip), * cx = ggml_init(ip);
    struct ggml_tensor * wr = ggml_new_tensor_2d(cw, ty, K, N);
    struct ggml_tensor * wp = ggml_new_tensor_2d(cp, ty, K, N);
    struct ggml_tensor * x  = ggml_new_tensor_2d(cp, GGML_TYPE_F32, K, T);
    ggml_backend_buffer_t br = ggml_backend_alloc_ctx_tensors_from_buft(cw, rb);
    ggml_backend_buffer_t bp = ggml_backend_alloc_ctx_tensors_from_buft(cp, ggml_backend_get_default_buffer_type(be));
    ggml_backend_buffer_set_usage(br, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    size_t nbw = ggml_nbytes(wp); unsigned char * w = malloc(nbw); size_t bs = ggml_type_size(ty);
    for (size_t i = 0; i < nbw; i++) w[i] = rand();
    for (size_t b = 0; b < nbw / bs; b++) { ggml_fp16_t h = ggml_fp32_to_fp16(0.01f + (rand() % 1000) * 1e-4f); memcpy(w + b * bs, &h, 2); }
    float * xv = malloc(sizeof(float) * K * T); for (int i = 0; i < K * T; i++) xv[i] = rand() / (float) RAND_MAX - 0.5f;
    ggml_backend_tensor_set(wr, w, 0, nbw); ggml_backend_tensor_set(wp, w, 0, nbw); ggml_backend_tensor_set(x, xv, 0, sizeof(float) * K * T);
    printf("repack extra set: %s\n", wr->extra ? "yes" : "NO");
    struct ggml_tensor * yr = ggml_mul_mat(cx, wr, x), * yp = ggml_mul_mat(cx, wp, x);
    struct ggml_cgraph * g = ggml_new_graph(cx); ggml_build_forward_expand(g, yr); ggml_build_forward_expand(g, yp);
    ggml_backend_buffer_t bo = ggml_backend_alloc_ctx_tensors_from_buft(cx, ggml_backend_get_default_buffer_type(be));
    ggml_backend_cpu_set_n_threads(be, getenv("TM_THREADS") ? atoi(getenv("TM_THREADS")) : 12);
    ggml_backend_graph_compute(be, g);
    float * a = malloc(sizeof(float) * N * T), * b = malloc(sizeof(float) * N * T);
    ggml_backend_tensor_get(yr, a, 0, sizeof(float) * N * T); ggml_backend_tensor_get(yp, b, 0, sizeof(float) * N * T);
    int bad = 0, nan = 0; double md = 0, mx = 0;
    for (int i = 0; i < N * T; i++) { if (isnan(a[i]) || isnan(b[i])) nan++; mx = fmax(mx, fabs(b[i])); double d = fabs(a[i] - b[i]) / fmax(1.0, fabs(b[i])); if (d > md) md = d; if (d > 1e-4 && bad++ < 4) printf("  t %d n %d: repack %f plain %f\n", i / N, i % N, a[i], b[i]); }
    printf("%s K %d N %d T %d: max rel diff %.2e, %d bad (max |y| %.2f, %d nan)\n", ggml_type_name(ty), K, N, T, md, bad, mx, nan);
    if (nan || mx == 0) bad++;
    ggml_backend_buffer_free(br); ggml_backend_buffer_free(bp); ggml_backend_buffer_free(bo); ggml_free(cw); ggml_free(cp); ggml_free(cx); ggml_backend_free(be);
    return bad != 0;
}
int main(int argc, char ** argv) {
    // layout is chosen per tensor at load from GGML_QS_TMAC (T-MAC tiles vs the 4-row interleave): run both
    int bad = 0; srand(3);
    const int T[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 37 };
    const char * modes[] = { NULL, "0", "1" };   // NULL = whatever the environment/default says
    for (int mi = 0; mi < 3; mi++) {
        if (mi == 0) { if (argc > 1) continue; } else setenv("GGML_QS_TMAC", modes[mi], 1);
        printf("== GGML_QS_TMAC=%s\n", mi == 0 ? "(default)" : modes[mi]);
        for (int i = 0; i < 10; i++) { bad += run(GGML_TYPE_QS2, 2048, 64, T[i]); bad += run(GGML_TYPE_QS3, 2048, 64, T[i]); bad += run(GGML_TYPE_QS2, 7680, 32, T[i]); bad += run(GGML_TYPE_QS3, 7680, 48, T[i]); }
        bad += run(GGML_TYPE_QS2, 2048, 7680, 512); bad += run(GGML_TYPE_QS3, 2048, 7680, 512); bad += run(GGML_TYPE_QS2, 7680, 2048, 512); bad += run(GGML_TYPE_QS3, 7680, 2048, 512);
        bad += run(GGML_TYPE_QS2, 7680, 2048, 7); bad += run(GGML_TYPE_QS3, 7680, 2048, 1); bad += run(GGML_TYPE_QS2, 2048, 7680, 4);
        bad += run(GGML_TYPE_QS2, 2048, 60, 3);   // 60 rows: not a multiple of 16 -> 4-row layout even with T-MAC on
    }
    printf(bad ? "FAILED\n" : "OK\n"); return bad != 0;
}
