// Q5_K / Q6_K x Q8_K multi-column dot: check against per-column mul_mat and micro-benchmark.
//   test-q5k-multicol [q5k|q6k] [m=128000] [k=2048] [threads=8] [reps=5] [--check-only] [--old]
// --old sets GGML_CPU_NO_NCOLS=1 (previous vec_dot-per-column path) for A/B timing.
// The check runs the same mul_mat with n=1..8 columns (new path) and with n=1 per column (always the old vec_dot) and
// requires identical F32 results.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct run_res { std::vector<float> out; double best_ms, avg_ms; };

static run_res run(ggml_backend_t be, ggml_tensor * w_host, const void * wdata, size_t wbytes, const std::vector<float> & x, int64_t k, int64_t m, int n, int reps) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(c, w_host->type, k, m);
    ggml_tensor * xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n);
    ggml_tensor * y = ggml_mul_mat(c, w, xt);
    ggml_cgraph * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    ggml_backend_tensor_set(w, wdata, 0, wbytes);
    ggml_backend_tensor_set(xt, x.data(), 0, sizeof(float) * k * n);
    run_res r; r.best_ms = 1e30; r.avg_ms = 0;
    ggml_backend_graph_compute(be, g); // warm up
    for (int i = 0; i < reps; i++) {
        double t0 = now_ms();
        ggml_backend_graph_compute(be, g);
        double t = now_ms() - t0;
        r.best_ms = std::min(r.best_ms, t); r.avg_ms += t / reps;
    }
    r.out.resize(m * n);
    ggml_backend_tensor_get(y, r.out.data(), 0, sizeof(float) * m * n);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    return r;
}

int main(int argc, char ** argv) {
    std::string ty = "q5k"; int64_t m = 128000, k = 2048; int threads = 8, reps = 5; bool check_only = false;
    int pos = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--check-only") check_only = true;
        else if (a == "--old") setenv("GGML_CPU_NO_NCOLS", "1", 1);
        else if (pos == 0) { ty = a; pos++; }
        else if (pos == 1) { m = atoll(argv[i]); pos++; }
        else if (pos == 2) { k = atoll(argv[i]); pos++; }
        else if (pos == 3) { threads = atoi(argv[i]); pos++; }
        else if (pos == 4) { reps = atoi(argv[i]); pos++; }
    }
    ggml_type type = ty == "q6k" ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, threads);

    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(c, type, k, m);
    const size_t wbytes = ggml_nbytes(w), bsz = ggml_type_size(type);
    std::vector<uint8_t> wd(wbytes);
    uint32_t s = 12345;
    for (size_t i = 0; i < wbytes; i++) { s = s * 1664525u + 1013904223u; wd[i] = s >> 24; }
    for (size_t b = 0; b < wbytes / bsz; b++) {
        s = s * 1664525u + 1013904223u;
        ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + (s >> 16 & 0xff) * 1e-5f);
        ggml_fp16_t dm = ggml_fp32_to_fp16(0.001f + (s >> 8 & 0xff) * 1e-5f);
        if (type == GGML_TYPE_Q5_K) { memcpy(&wd[b * bsz], &d, 2); memcpy(&wd[b * bsz + 2], &dm, 2); }
        else { memcpy(&wd[b * bsz + bsz - 2], &d, 2); }
    }
    std::vector<float> x(k * 8);
    for (auto & v : x) { s = s * 1664525u + 1013904223u; v = ((s >> 8) / 16777216.0f - 0.5f) * 4.0f; }

    printf("%s m=%lld k=%lld threads=%d reps=%d%s\n", ty.c_str(), (long long) m, (long long) k, threads, reps, getenv("GGML_CPU_NO_NCOLS") ? " [old path]" : "");

    // reference: one column at a time (ne11 == 1 never takes the multi-column path)
    std::vector<std::vector<float>> ref(8);
    for (int j = 0; j < 8; j++) {
        std::vector<float> xj(x.begin() + j * k, x.begin() + (j + 1) * k);
        ref[j] = run(be, w, wd.data(), wbytes, xj, k, m, 1, 1).out;
    }
    int rc = 0;
    double best1 = 0;
    for (int n = 1; n <= 8; n++) {
        run_res r = run(be, w, wd.data(), wbytes, std::vector<float>(x.begin(), x.begin() + n * k), k, m, n, check_only ? 1 : reps);
        long long diff = 0; double maxd = 0;
        for (int j = 0; j < n; j++) for (int64_t i = 0; i < m; i++) {
            float a = r.out[j * m + i], b = ref[j][i];
            if (memcmp(&a, &b, 4) != 0) { diff++; maxd = std::max(maxd, (double) std::fabs(a - b)); }
        }
        if (check_only) printf("n=%d  %s  (%lld/%lld values differ from per-column, max |d|=%g)\n", n, diff ? "DIFF" : "bit-identical", diff, (long long) m * n, maxd);
        else {
            if (n == 1) best1 = r.best_ms;
            printf("n=%d  best %8.2f ms  avg %8.2f ms  (+%.2f ms per extra column vs n=1)  %s\n", n, r.best_ms, r.avg_ms, n > 1 ? (r.best_ms - best1) / (n - 1) : 0.0, diff ? "DIFF" : "bit-identical");
        }
        if (diff) rc = 1;
    }
    return rc;
}
