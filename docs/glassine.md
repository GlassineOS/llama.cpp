# GlassineOS changes to llama.cpp

This fork carries the changes the GlassineOS assistant needs to run LFM3-Omni-2B on a
slow arm64 tablet CPU (SDM636: 4 Cortex-A73 + 4 Cortex-A53 class cores, ARMv8.0 NEON, no
dot-product instructions, ~8 GB/s memory read). The measurements and the decisions behind
every change are in the assistant repository's model log (`docs/model.md` in
GlassineOS/assistant); this page says what is in the fork and how to use and test it.

## Branches

- `glassine/<upstream build>` (now `glassine/b13438`) is the trunk: upstream at that build
  plus our commits. Changes come in by pull request, one topic each.
- The assistant pins a commit of the trunk as its submodule `engine/llama.cpp`; the
  `glassine-assistant` package pins the same commit as its second source.
- The fork has no CI of its own: build and run the tests below before merging, and say in
  the pull request what ran where (host, qemu-aarch64, the tablet).

## What we changed

| Topic | Where | What |
|---|---|---|
| QS2 / QS3 weight types | `ggml` (78bcb50) | 2.5 and 3.5 bits per weight: groups of 32 with an fp16 scale on a symmetric grid, used with a per-weight Hadamard rotation (`prism.hadamard`). |
| 4-row interleaved QS kernels | `ggml-cpu/repack.cpp` (d14ebee) | weights of 4 rows interleaved at load, one unpack for 4 rows. |
| Encoders in the repack buffer | `mtmd` (27e3624) | the vision, audio and speech encoders use the interleaved 4-bit kernels too (image encoder 30 → 15 s). |
| Speech generation | `mtmd` (#1, #2) | async speech pipeline; speech steps leave out the 128k-row output layer (`llama_set_logits`); MaskGIT passes compute only the sampled codebooks. |
| Several tokens per weight read (QS) | `ggml-cpu/repack.cpp` (#3) | 2- and 3-row gemm over the 4-row interleave; a 16-row layout behind `GGML_QS_16ROW=1`. |
| Several tokens per weight read (Q5_K / Q6_K) | `arch/arm/quants.c`, `ggml-cpu.c` (#4) | `ggml_vec_dot_q5_K_q8_K_ncols` / `_q6_K_`: one unpack for up to 4 columns; used for 2–8 columns (the output layer when several positions need logits, e.g. checking drafts). `GGML_CPU_NO_NCOLS=1` = the old path. |
| Lookup-table (T-MAC) matmul for QS | `ggml-cpu/repack.cpp` (#5) | 16-row layout chosen at load (rows % 16 == 0); the signed sums of each group of 4 activations are tabulated once per token and picked by the weight bits (`TBL` per bit plane). Exact (int16) and int8 tables; int8 by default. |
| QS3_256 weight type | `ggml`, `ggml-cpu/repack.cpp` | 3.06 bits per weight: the QS3 grid with one scale per 256 weights. Lookup-table kernels only (one activation scale per 256, integer sums over the group); without them (`GGML_QS_TMAC=0`, non-ARM) a plain C `vec_dot`, which is slow. |
| Output-layer screen | `src/models/lfm3.cpp`, `ggml-cpu/ops.cpp` | optional tensor `output_screen.weight` (2-bit rotated copy of the output layer): scores all words coarsely, then computes the best K exactly. `LLAMA_OUTPUT_SCREEN_K` (default 64, `0` = full layer). |

## Switches (environment, read once per process)

| Variable | Values | Default |
|---|---|---|
| `GGML_QS_TMAC` | `0` = the 4-row layout and kernels, `1` = lookup tables | `1` on aarch64 with NEON, else `0` |
| `GGML_QS_TMAC_I8` | unset = int8 tables for every row count; `auto` = int8 for 2–4 rows, exact otherwise; `0` = exact tables only | int8 everywhere |
| `GGML_QS_NO_REPACK` | set = no interleaving, plain `vec_dot` (the reference) | unset |
| `GGML_QS_16ROW` | `1` = the 16-row layout for the old kernels | unset |
| `GGML_CPU_NO_NCOLS` | `1` = Q5_K / Q6_K one column at a time | unset |

They exist for A/B measurements from one binary; the defaults are the fastest measured
settings.

## Tests

- `tests/test-qs-kernels`, `test-qs16-kernels`: the interleaved kernels against `vec_dot`.
- `tests/test-qs-tmac-kernels`: tables against an independent formula, int8 matmul
  bit-identical to the scalar reference, exact matmul = `vec_dot`; 1–9 rows, QS2/QS3, K up to
  7680, extreme inputs; a fixed-input digest that must match between qemu-aarch64 (NEON)
  and x86 (scalar).
- `tests/test-qs-repack-op`: through the CPU backend for every switch combination (each
  in its own process, since the switches are read once); `quick` for qemu.
- `tests/test-qs-extreme`: saturation and int16-headroom cases for the 4-row kernels.
- `tests/test-q5k-multicol`: multi-column Q5_K/Q6_K bit-identical to one column at a time
  (`./test-q5k-multicol q5k 128000 2048 THREADS REPS [--old]` doubles as the benchmark).
- `tests/test-qs3-256`: QS3_256 against the float product and, bit for bit, the scalar reference; the digest it prints
  must match between qemu-aarch64 and x86. `tests/test-refine-top-k`: the exact second step of the output-layer screen.
- `test-backend-ops -o MUL_MAT` for q5_K/q6_K.

Run the aarch64 tests under `qemu-aarch64-static` in a container (no host binfmt
registration needed); for speed, run static aarch64 builds (`-DGGML_CPU_ARM_ARCH=armv8-a
-DGGML_OPENMP=OFF`) on the tablet itself.

## Measuring accuracy

Compare kernel variants by mean KL divergence against the 16-bit model's logits over many
chunks (`llama-perplexity --kl-divergence`, ≥ 30 chunks of 512 tokens), not by perplexity
over a few chunks: a change of the float summation order alone (relative noise ~10⁻⁷) moves
this model's perplexity by up to ±0.5 % with no fixed sign. The int8 tables cost +0.0006
(German) / +0.0003 (English) mean KL, inside the ±0.005 error.
