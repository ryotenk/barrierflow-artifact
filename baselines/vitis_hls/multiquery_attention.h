// ============================================================================
// multiquery_attention.h -- BarrierFlow HLS baseline, stage 3
//
// Multi-query linear attention: one shared K/V projection, H query heads.
// Source of truth:
// compiler/barrierflow/experiments/multiquery_attention.py
//
//   kv    : SV[d][v]    = sum_n Kp[n][d] * V[n][v]      (Kp read transposed)
//   ksum  : sK[d]       = sum_n Kp[n][d]
//   per head h:
//     num_h : num[n][v] = sum_d Qp_h[n][d] * SV[d][v]   <-- ALL H read SV
//     den_h : den[n]    = sum_d Qp_h[n][d] * sK[d]      <-- ALL H read sK
//     inv_h : inv[n]    = 1 / den[n]
//     acc_h : acc[n][v] = num[n][v] * inv[n]
//   proj  : out         = acc_0 + acc_1 + ... + acc_{H-1}
//
// WHY THIS WORKLOAD, AND WHY SECOND.
//
// Stage 2 measured linear attention, whose fork is TWO-way: kv and ksum both
// read Kp.  Here the fork is H-WAY: every head's num_h reads the same SV, and
// every head's den_h reads the same sK.  That is the same structure the two
// neighbouring compilers resolve by duplication --
//
//   HIDA        EliminateMultiConsumer   fires on consumers >= 2, one buffer
//                                        per consumer (baselines/hida/)
//   Stream-HLS  SingleStoreMultipleLoads fires on loads > 1, one FULL-SIZE
//                                        alloc per load (baselines/stream_hls/)
//
// -- so at H=4 both would make four copies of SV, unpriced.  Stage 2 already
// showed Vitis HLS refuses the shared read outright under DATAFLOW
// ([HLS 200-779]) and that the hand duplication is what costs the BRAM.  This
// file asks whether that cost scales with H, which is the question a source
// reading cannot answer.
//
// DIMENSIONS.  N=64, Df=Dv=32 -- NOT stage 2's 128/64/64.  These are the
// dimensions BarrierFlow's measured multiquery point actually used
// (generate_results.py: heads=2, N=64, Df=32, Dv=32), so the H=2 column is a
// like-for-like comparison against round v10 rather than a re-scaled one.
//
// One variant is selected with -DMQ_VARIANT=<n> and the head count with
// -DMQ_HEADS=<h>; the top function is always `multiquery_attention`, so one
// TCL loop synthesizes the whole sweep.
// ============================================================================
#ifndef MULTIQUERY_ATTENTION_H
#define MULTIQUERY_ATTENTION_H

#include <ap_fixed.h>

#define MQ_N   64   // sequence length
#define MQ_DF  32   // feature dim
#define MQ_DV  32   // value dim

#ifndef MQ_HEADS
#define MQ_HEADS 2
#endif
#if MQ_HEADS < 1 || MQ_HEADS > 4
#error "MQ_HEADS must be 1..4 -- the head bodies are written out to 4"
#endif

typedef ap_fixed<32, 16> data_t;   // q16.16 -- the BarrierFlow element type.
                                   // 32 bits is what sets every BRAM figure.
typedef ap_fixed<48, 32> acc_t;    // accumulator: registers only, no BRAM effect

#ifndef MQ_VARIANT
#define MQ_VARIANT 2
#endif

// ---------------------------------------------------------------------------
// Variant decode.  Same axes as stage 2 (linear_attention.h), so the two
// sweeps are read the same way.
//
//   MQ_STRUCT  1 monolithic, inputs copied into local arrays (HLS may re-bank)
//              2 monolithic, inputs used as top-level arguments (it may not)
//              3 dataflow, SV and sK shared by all H heads   -> expect 200-779
//              4 dataflow, SV and sK duplicated per head     -> the workaround
//   MQ_PART    0 none | 4 cyclic factor=4 dim=2
//              99 complete dim=2  (the idiom Xilinx's own matmul examples use)
//              16 cyclic factor=16, per-array, on the dimension that array's
//                 unrolled access actually varies over
//   MQ_PIPE    pipeline the innermost loop of every op
//   MQ_UNROLL  unroll factor on the reduction loops (0 = none)
//   MQ_FUSE    fuse kv and ksum into one loop nest (the shared read of Kp
//              disappears by CSE) AND fuse num_h/den_h per head, so each
//              head touches SV and sK once.  HLS's best case -- and the one
//              an experienced user would actually write.
//   MQ_FLAT    internal arrays are flat 1D at row pitch MQ_DF/MQ_DV, the way
//              a BarrierFlow pool holds them, instead of 2D
// ---------------------------------------------------------------------------
#if   MQ_VARIANT == 1     /* A0  no pragmas at all */
  #define MQ_STRUCT 1
  #define MQ_PIPE   0
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 2     /* A1  pipeline only -- the baseline idiom */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 3     /* A2  + cyclic factor=4 on dim 2 */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   4
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 4     /* A3  + complete dim 2 -- Xilinx matmul idiom */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   99
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 5     /* A4  + complete dim 2 + unroll 8 */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   99
  #define MQ_UNROLL 8
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 6     /* A5  kv/ksum and num/den FUSED, pipeline only */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   1
  #define MQ_FLAT   0
#elif MQ_VARIANT == 7     /* A6  fused + complete dim 2 */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   99
  #define MQ_UNROLL 0
  #define MQ_FUSE   1
  #define MQ_FLAT   0
#elif MQ_VARIANT == 8     /* B1  inputs are interfaces, pipeline only */
  #define MQ_STRUCT 2
  #define MQ_PIPE   1
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 9     /* B2  interfaces + complete dim 2 attempted */
  #define MQ_STRUCT 2
  #define MQ_PIPE   1
  #define MQ_PART   99
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 10    /* C1  DATAFLOW, SV and sK shared by all H heads.
                             The H-way analogue of stage 2's v10.  Expect
                             [HLS 200-779] -- and expect it to name SV, which
                             is the tensor H heads read. */
  #define MQ_STRUCT 3
  #define MQ_PIPE   1
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 11    /* C2  DATAFLOW, SV and sK duplicated H ways.
                             THE HEADLINE VARIANT.  Its BRAM against v2's is
                             the price of H-way concurrency, and how it moves
                             from H=2 to H=4 is the whole question. */
  #define MQ_STRUCT 4
  #define MQ_PIPE   1
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 12    /* D1  flat pool layout, pipeline only */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   0
  #define MQ_UNROLL 0
  #define MQ_FUSE   0
  #define MQ_FLAT   1
#elif MQ_VARIANT == 13    /* A7  16 LANES: tailored cyclic-16 + unroll 16.
                             Matches BarrierFlow's 16-bank pools.  Partition
                             dim is chosen PER ARRAY to match the dimension
                             its unrolled access varies over -- kv unrolls n,
                             num unrolls d, so Kp/V want dim=1 and Qp wants
                             dim=2. */
  #define MQ_STRUCT 1
  #define MQ_PIPE   1
  #define MQ_PART   16
  #define MQ_UNROLL 16
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#elif MQ_VARIANT == 14    /* C3  16 LANES + dataflow + H-way duplication.
                             The true head-to-head: concurrent heads,
                             port-legal, same bank count as BarrierFlow. */
  #define MQ_STRUCT 4
  #define MQ_PIPE   1
  #define MQ_PART   16
  #define MQ_UNROLL 16
  #define MQ_FUSE   0
  #define MQ_FLAT   0
#else
  #error "MQ_VARIANT must be 1..14"
#endif

// The top signature carries H query projections.  Heads above MQ_HEADS are
// still present as arguments so the interface is constant across the sweep;
// unused ones are read once and discarded, which costs nothing but keeps the
// port list -- and therefore the interface BRAM -- comparable across H.
void multiquery_attention(const data_t Kp [MQ_N][MQ_DF],
                          const data_t V  [MQ_N][MQ_DV],
                          const data_t Qp0[MQ_N][MQ_DF],
                          const data_t Qp1[MQ_N][MQ_DF],
                          const data_t Qp2[MQ_N][MQ_DF],
                          const data_t Qp3[MQ_N][MQ_DF],
                          data_t out[MQ_N][MQ_DV]);

#endif  // MULTIQUERY_ATTENTION_H
