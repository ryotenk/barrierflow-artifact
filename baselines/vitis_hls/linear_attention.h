// ============================================================================
// linear_attention.h -- BarrierFlow HLS baseline, stage 2
//
// Linear attention, the project's primary worked example.  Source of truth:
// compiler/barrierflow/experiments/linear_attention.py
//
//   kv   : SV[d][v]   = sum_n Kp[n][d] * V[n][v]     (Kp read transposed)
//   ksum : sK[d]      = sum_n Kp[n][d]
//   num  : num[n][v]  = sum_d Qp[n][d] * SV[d][v]
//   den  : den[n]     = sum_d Qp[n][d] * sK[d]
//   inv  : inv[n]     = 1 / den[n]
//   out  : out[n][v]  = num[n][v] * inv[n]
//
// Dependences: kv->num, ksum->den, den->inv, num->out, inv->out.
// TWO independent forks, and both are shared-read hotspots:
//     kv  || ksum   both read Kp
//     num || den    both read Qp
//
// One variant is selected with -DLA_VARIANT=<n>; the top function is always
// `linear_attention`, so one TCL loop synthesizes them all.
// ============================================================================
#ifndef LINEAR_ATTENTION_H
#define LINEAR_ATTENTION_H

#include <ap_fixed.h>

#define LA_N  128   // sequence length
#define LA_DF  64   // feature dim
#define LA_DV  64   // value dim

typedef ap_fixed<32, 16> data_t;   // q16.16 -- the BarrierFlow element type.
                                   // 32 bits is what sets every BRAM figure.
typedef ap_fixed<48, 32> acc_t;    // accumulator: registers only, no BRAM effect

#ifndef LA_VARIANT
#define LA_VARIANT 2
#endif

// ---------------------------------------------------------------------------
// Variant decode.
//
//   LA_STRUCT  1 monolithic, inputs copied into local arrays (HLS may re-bank)
//              2 monolithic, inputs used as top-level arguments (it may not)
//              3 dataflow, Kp and Qp shared by two processes each
//              4 dataflow, Kp and Qp duplicated by hand (the 200-779 workaround)
//   LA_PART    0 none | 4 cyclic factor=4 dim=2 | 8 cyclic factor=8 dim=2
//              99 complete dim=2  (the idiom Xilinx's own matmul examples use)
//              16 cyclic factor=16 on the dimension each array's unrolled
//                 access varies over -- per-array, not one rule for all
//   LA_PIPE    pipeline the innermost loop of every op
//   LA_UNROLL  unroll factor on the reduction loops (0 = none)
//   LA_FUSE    fuse kv and ksum into one loop nest, so the shared read of Kp
//              lands inside a single scheduling region -- HLS's best case,
//              and the one stage 1 showed it handles well
//   LA_FLAT    internal arrays are flat 1D at row pitch LA_DF, the way a
//              BarrierFlow pool holds them, instead of 2D
// ---------------------------------------------------------------------------
#if   LA_VARIANT == 1     /* A0  no pragmas at all -- stage 1 says try this */
  #define LA_STRUCT 1
  #define LA_PIPE   0
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 2     /* A1  pipeline only -- the baseline idiom */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 3     /* A2  + cyclic factor=4 on dim 2 */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   4
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 4     /* A3  + complete dim 2 -- Xilinx matmul idiom */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   99
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 5     /* A4  + unroll 8 on the reduction loops */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   99
  #define LA_UNROLL 8
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 6     /* A5  kv and ksum FUSED, pipeline only */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   1
  #define LA_FLAT   0
#elif LA_VARIANT == 7     /* A6  fused + complete dim 2 */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   99
  #define LA_UNROLL 0
  #define LA_FUSE   1
  #define LA_FLAT   0
#elif LA_VARIANT == 8     /* B1  inputs are interfaces, pipeline only */
  #define LA_STRUCT 2
  #define LA_PIPE   1
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 9     /* B2  interfaces + complete dim 2 attempted */
  #define LA_STRUCT 2
  #define LA_PIPE   1
  #define LA_PART   99
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 10    /* C1  dataflow, Kp and Qp shared -- expect 200-779 */
  #define LA_STRUCT 3
  #define LA_PIPE   1
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 11    /* C2  dataflow, Kp and Qp duplicated by hand */
  #define LA_STRUCT 4
  #define LA_PIPE   1
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 13    /* A7  16 LANES: tailored cyclic-16 + unroll 16.
                             Matches BarrierFlow's published 16-lane point.
                             Partition dim is chosen PER ARRAY to match the
                             dimension its unrolled access actually varies
                             over -- kv unrolls n, num unrolls d, so Kp/V want
                             dim=1 and Qp wants dim=2.  One factor on one dim
                             for all arrays cannot serve both. */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   16
  #define LA_UNROLL 16
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 14    /* C3  16 LANES + dataflow + hand duplication.
                             The true head-to-head: concurrent ops, port-legal,
                             same lane count as BarrierFlow. */
  #define LA_STRUCT 4
  #define LA_PIPE   1
  #define LA_PART   16
  #define LA_UNROLL 16
  #define LA_FUSE   0
  #define LA_FLAT   0
#elif LA_VARIANT == 12    /* D1  flat pool layout, pipeline only */
  #define LA_STRUCT 1
  #define LA_PIPE   1
  #define LA_PART   0
  #define LA_UNROLL 0
  #define LA_FUSE   0
  #define LA_FLAT   1
#else
  #error "LA_VARIANT must be 1..14"
#endif

void linear_attention(const data_t Kp[LA_N][LA_DF],
                      const data_t V [LA_N][LA_DV],
                      const data_t Qp[LA_N][LA_DF],
                      data_t out[LA_N][LA_DV]);

#endif  // LINEAR_ATTENTION_H
