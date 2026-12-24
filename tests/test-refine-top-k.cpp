// internal op ggml_internal_refine_top_k: the k best rows of every column get the exact product, the others keep the coarse score

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static bool run(ggml_type type, int64_t n, int64_t n_row, int64_t n_col, int k, int n_threads) {
    std::mt19937 rng(42 + n_col + k);
    std::normal_distribution<float> nd;

    ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type,          n,     n_row);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n,     n_col);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_row, n_col);
    ggml_tensor * exact = ggml_mul_mat(ctx, w, x);
    ggml_tensor * args[] = { x, w };
    ggml_tensor * out = ggml_custom_inplace(ctx, ggml_dup(ctx, a), args, 2, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_refine_top_k"));
    out->op_params[GGML_INTERNAL_OP_PARAMS] = k;

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, n_threads);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, exact);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    std::vector<float> wf(n*n_row), xf(n*n_col), af(n_row*n_col), of(n_row*n_col), ef(n_row*n_col);
    for (auto & v : wf) { v = nd(rng); }
    for (auto & v : xf) { v = nd(rng); }
    for (auto & v : af) { v = nd(rng); }
    std::vector<uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(type, wf.data(), wq.data(), 0, n_row, n, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(a, af.data(), 0, ggml_nbytes(a));
    ggml_backend_graph_compute(be, gf);
    ggml_backend_tensor_get(out,   of.data(), 0, ggml_nbytes(out));
    ggml_backend_tensor_get(exact, ef.data(), 0, ggml_nbytes(exact));

    int bad = 0;
    std::vector<int> ix(n_row);
    for (int64_t c = 0; c < n_col; c++) {
        const float * ac = af.data() + c*n_row, * oc = of.data() + c*n_row, * ec = ef.data() + c*n_row;
        std::iota(ix.begin(), ix.end(), 0);
        std::sort(ix.begin(), ix.end(), [&](int i, int j) { return ac[i] > ac[j]; });
        for (int64_t r = 0; r < n_row; r++) {
            const int i = ix[r];
            const bool ok = r < k ? std::fabs(oc[i] - ec[i]) <= 1e-3f*(1.0f + std::fabs(ec[i])) : oc[i] == ac[i];
            bad += !ok;
        }
    }
    printf("%-5s n %lld rows %lld cols %lld k %d threads %d: %s\n", ggml_type_name(type), (long long) n, (long long) n_row,
            (long long) n_col, k, n_threads, bad ? "FAILED" : "OK");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return bad == 0;
}

// speed of the whole output layer: full (--type, plain buffer) against 2-bit screen (repacked) + refine; random weights
static ggml_backend_buffer_type_t repack_buft() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = get ? get(dev) : nullptr; b && *b; b++) {
        if (strstr(ggml_backend_buft_name(*b), "REPACK")) {
            return *b;
        }
    }
    return nullptr;
}

static void bench(int64_t n, int64_t n_row, int k, int n_threads, int reps) {
    ggml_init_params ip = { ggml_tensor_overhead()*8, nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_context * cs = ggml_init(ip);
    ggml_tensor * w  = ggml_new_tensor_2d(cw, GGML_TYPE_Q5_K, n, n_row);
    ggml_tensor * h  = ggml_new_tensor_2d(cw, GGML_TYPE_F32,  n, n);
    ggml_tensor * sc = ggml_new_tensor_2d(cs, GGML_TYPE_QS2,  n, n_row);
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be);
    ggml_backend_buffer_type_t rb = repack_buft();
    printf("screen buffer: %s\n", rb ? ggml_backend_buft_name(rb) : "plain");
    ggml_backend_buffer_t bs = ggml_backend_alloc_ctx_tensors_from_buft(cs, rb ? rb : ggml_backend_get_default_buffer_type(be));
    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    {
        std::vector<float> f(n*64);
        for (auto & v : f) { v = nd(rng); }
        std::vector<uint8_t> q(ggml_nbytes(w)), row(ggml_row_size(GGML_TYPE_Q5_K, n)*64);
        ggml_quantize_chunk(GGML_TYPE_Q5_K, f.data(), row.data(), 0, 64, n, nullptr);
        for (size_t o = 0; o < q.size(); o += row.size()) { memcpy(q.data() + o, row.data(), std::min(row.size(), q.size() - o)); }
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
        std::vector<uint8_t> s(ggml_nbytes(sc));
        for (size_t o = 0; o < s.size(); o += 10) {
            s[o] = 0; s[o + 1] = 0x3c;   // scale 1.0 (fp16)
            for (int i = 2; i < 10; i++) { s[o + i] = (uint8_t) rng(); }
        }
        ggml_backend_tensor_set(sc, s.data(), 0, s.size());
        std::vector<float> hv(n*n);
        for (int64_t i = 0; i < n*n; i++) { hv[i] = __builtin_parityll((uint64_t) (i/n) & (uint64_t) (i%n)) ? -1.0f : 1.0f; }
        ggml_backend_tensor_set(h, hv.data(), 0, ggml_nbytes(h));
    }
    ggml_threadpool_params tp = ggml_threadpool_params_default(n_threads);
    tp.poll = 0;
    ggml_backend_cpu_set_n_threads(be, n_threads);
    ggml_backend_cpu_set_threadpool(be, ggml_threadpool_new(&tp));
    for (int cols = 1; cols <= 4; cols++) {
        double best[3] = { 1e9, 1e9, 1e9 };
        for (int mode = 0; mode < 3; mode++) {   // 0 = full, 1 = screen without refine, 2 = screen + refine
            ggml_init_params ig = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
            ggml_context * cg = ggml_init(ig);
            ggml_tensor * x = ggml_new_tensor_2d(cg, GGML_TYPE_F32, n, cols);
            ggml_tensor * out;
            if (mode == 0) {
                out = ggml_mul_mat(cg, w, x);
            } else {
                ggml_tensor * r = ggml_mul_mat(cg, h, x);
                ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
                out = ggml_mul_mat(cg, sc, r);
                if (mode == 2) {
                    ggml_tensor * args[] = { x, w };
                    out = ggml_custom_inplace(cg, out, args, 2, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_refine_top_k"));
                    out->op_params[GGML_INTERNAL_OP_PARAMS] = k;
                }
            }
            ggml_cgraph * gf = ggml_new_graph(cg);
            ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(cg, be);
            std::vector<float> xf(n*cols);
            for (auto & v : xf) { v = nd(rng); }
            ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
            for (int i = 0; i < reps; i++) {
                const int64_t t = ggml_time_us();
                ggml_backend_graph_compute(be, gf);
                best[mode] = std::min(best[mode], (ggml_time_us() - t)/1000.0);
            }
            ggml_backend_buffer_free(bg);
            ggml_free(cg);
        }
        printf("rows %lld threads %d outputs %d: full %6.2f ms | screen %6.2f | screen + refine %d: %6.2f ms\n", (long long) n_row, n_threads, cols, best[0], best[1], k, best[2]);
        fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "--bench")) {   // --bench THREADS [K] [REPS]
        ggml_time_init();
        bench(2048, 128000, argc > 3 ? atoi(argv[3]) : 64, argc > 2 ? atoi(argv[2]) : 4, argc > 4 ? atoi(argv[4]) : 15);
        return 0;
    }
    bool ok = true;
    for (ggml_type t : { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0, GGML_TYPE_F32 }) {
        for (int cols : { 1, 2, 5 }) {
            for (int k : { 1, 64, 1003 }) {   // 1003 = every row (rows not a multiple of 8)
                ok = run(t, 256, 1003, cols, k, cols == 1 ? 1 : 4) && ok;
            }
        }
    }
    return ok ? 0 : 1;
}
