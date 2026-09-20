// ============================================================================
// linear_attention.cpp -- BarrierFlow HLS baseline, stage 2
//
// See linear_attention.h for the operator definition and the variant decode.
//
// Method notes, so the source answers the "you wrote it to lose" objection:
//
//  * The arithmetic is IDENTICAL in every variant.  Only structure and pragmas
//    change.  Diff any two variants and the only differences are #pragma lines
//    and how the arrays are declared.
//  * The loop nests are the canonical triple-loop matmul and the canonical
//    reduction, with the reduction innermost -- the form Xilinx's own examples
//    use, not a hand-tuned rewrite.
//  * Variant 1 (A0) carries NO pragmas at all.  Stage 1 found that the naive
//    `cyclic factor=4` was worse than saying nothing, so the empty set is a
//    real contender and is swept like any other.
//  * Variants 6 and 7 (A5/A6) FUSE kv into ksum, which is what an experienced
//    user would do with this operator, and which makes the shared read of Kp
//    disappear by common-subexpression elimination.  That is a genuine threat
//    to the framing, so it is measured rather than omitted.
// ============================================================================

#include "linear_attention.h"

// ###########################################################################
// # Ops -- 2D layout (variants 1..11)
// ###########################################################################
#if !LA_FLAT

// --- kv : SV = Kp^T @ V ----------------------------------------------------
static void op_kv(const data_t Kp[LA_N][LA_DF],
                  const data_t V[LA_N][LA_DV],
                  data_t SV[LA_DF][LA_DV]) {
KV_D:
  for (int d = 0; d < LA_DF; d++) {
  KV_V:
    for (int v = 0; v < LA_DV; v++) {
#if LA_UNROLL
#pragma HLS pipeline II=1
#endif
      acc_t s = 0;
    KV_N:
      for (int n = 0; n < LA_N; n++) {
#if LA_UNROLL == 16
#pragma HLS unroll factor=16
#elif LA_UNROLL == 8
#pragma HLS unroll factor=8
#elif LA_PIPE
#pragma HLS pipeline II=1
#endif
        s += (acc_t)(Kp[n][d] * V[n][v]);
      }
      SV[d][v] = (data_t)s;
    }
  }
}

// --- ksum : sK = sum(Kp, axis=0) -------------------------------------------
static void op_ksum(const data_t Kp[LA_N][LA_DF], data_t sK[LA_DF]) {
KS_D:
  for (int d = 0; d < LA_DF; d++) {
    acc_t s = 0;
  KS_N:
    for (int n = 0; n < LA_N; n++) {
#if LA_PIPE
#pragma HLS pipeline II=1
#endif
      s += (acc_t)Kp[n][d];
    }
    sK[d] = (data_t)s;
  }
}

// --- kv and ksum fused: what an experienced user writes for THIS operator ---
static void op_kv_ksum_fused(const data_t Kp[LA_N][LA_DF],
                             const data_t V[LA_N][LA_DV],
                             data_t SV[LA_DF][LA_DV],
                             data_t sK[LA_DF]) {
KVS_D:
  for (int d = 0; d < LA_DF; d++) {
    acc_t sk = 0;
  KVS_V:
    for (int v = 0; v < LA_DV; v++) {
      acc_t s = 0;
    KVS_N:
      for (int n = 0; n < LA_N; n++) {
#if LA_PIPE
#pragma HLS pipeline II=1
#endif
        data_t k = Kp[n][d];
        s += (acc_t)(k * V[n][v]);
        if (v == 0) sk += (acc_t)k;   // the reduction rides the same load
      }
      SV[d][v] = (data_t)s;
    }
    sK[d] = (data_t)sk;
  }
}

// --- num : num = Qp @ SV ---------------------------------------------------
static void op_num(const data_t Qp[LA_N][LA_DF],
                   const data_t SV[LA_DF][LA_DV],
                   data_t num[LA_N][LA_DV]) {
NM_N:
  for (int n = 0; n < LA_N; n++) {
  NM_V:
    for (int v = 0; v < LA_DV; v++) {
#if LA_UNROLL
#pragma HLS pipeline II=1
#endif
      acc_t s = 0;
    NM_D:
      for (int d = 0; d < LA_DF; d++) {
#if LA_UNROLL == 16
#pragma HLS unroll factor=16
#elif LA_UNROLL == 8
#pragma HLS unroll factor=8
#elif LA_PIPE
#pragma HLS pipeline II=1
#endif
        s += (acc_t)(Qp[n][d] * SV[d][v]);
      }
      num[n][v] = (data_t)s;
    }
  }
}

// --- den : den = Qp @ sK ---------------------------------------------------
static void op_den(const data_t Qp[LA_N][LA_DF],
                   const data_t sK[LA_DF],
                   data_t den[LA_N]) {
DN_N:
  for (int n = 0; n < LA_N; n++) {
    acc_t s = 0;
  DN_D:
    for (int d = 0; d < LA_DF; d++) {
#if LA_PIPE
#pragma HLS pipeline II=1
#endif
      s += (acc_t)(Qp[n][d] * sK[d]);
    }
    den[n] = (data_t)s;
  }
}

// --- inv : inv = 1/den -----------------------------------------------------
static void op_inv(const data_t den[LA_N], data_t inv[LA_N]) {
IV_N:
  for (int n = 0; n < LA_N; n++) {
#if LA_PIPE
#pragma HLS pipeline II=1
#endif
    data_t d = den[n];
    inv[n] = (d == (data_t)0) ? (data_t)0 : (data_t)((data_t)1 / d);
  }
}

// --- out : out = num * inv (broadcast over v) ------------------------------
static void op_out(const data_t num[LA_N][LA_DV],
                   const data_t inv[LA_N],
                   data_t out[LA_N][LA_DV]) {
OT_N:
  for (int n = 0; n < LA_N; n++) {
    data_t iv = inv[n];
  OT_V:
    for (int v = 0; v < LA_DV; v++) {
#if LA_PIPE
#pragma HLS pipeline II=1
#endif
      out[n][v] = (data_t)(num[n][v] * iv);
    }
  }
}

// --- load helpers, used by the local-copy and dataflow structures ----------
static void load2d_df(const data_t src[LA_N][LA_DF], data_t dst[LA_N][LA_DF]) {
LD_N:
  for (int n = 0; n < LA_N; n++) {
  LD_D:
    for (int d = 0; d < LA_DF; d++) {
#pragma HLS pipeline II=1
      dst[n][d] = src[n][d];
    }
  }
}

#if LA_STRUCT == 4
static void load2d_df_dup(const data_t src[LA_N][LA_DF],
                          data_t a[LA_N][LA_DF], data_t b[LA_N][LA_DF]) {
LDD_N:
  for (int n = 0; n < LA_N; n++) {
  LDD_D:
    for (int d = 0; d < LA_DF; d++) {
#pragma HLS pipeline II=1
      data_t x = src[n][d];
      a[n][d] = x;
      b[n][d] = x;
    }
  }
}
#endif

#endif  // !LA_FLAT

// ###########################################################################
// # Top level
// ###########################################################################

// ---------------------------------------------------------------------------
// STRUCT 1 -- monolithic, inputs copied into local arrays.
// HLS owns every internal array and may re-bank it freely.  This is HLS at
// its best and it is the fair headline baseline.
// ---------------------------------------------------------------------------
#if LA_STRUCT == 1 && !LA_FLAT

void linear_attention(const data_t Kp[LA_N][LA_DF],
                      const data_t V [LA_N][LA_DV],
                      const data_t Qp[LA_N][LA_DF],
                      data_t out[LA_N][LA_DV]) {
  data_t Kp_l[LA_N][LA_DF];
  data_t V_l [LA_N][LA_DV];
  data_t Qp_l[LA_N][LA_DF];
  data_t SV  [LA_DF][LA_DV];
  data_t num [LA_N][LA_DV];
  data_t sK  [LA_DF];
  data_t den [LA_N];
  data_t inv [LA_N];
#if LA_PART == 4
#pragma HLS array_partition variable=Kp_l type=cyclic factor=4 dim=2
#pragma HLS array_partition variable=V_l  type=cyclic factor=4 dim=2
#pragma HLS array_partition variable=Qp_l type=cyclic factor=4 dim=2
#pragma HLS array_partition variable=SV   type=cyclic factor=4 dim=2
#elif LA_PART == 8
#pragma HLS array_partition variable=Kp_l type=cyclic factor=8 dim=2
#pragma HLS array_partition variable=V_l  type=cyclic factor=8 dim=2
#pragma HLS array_partition variable=Qp_l type=cyclic factor=8 dim=2
#pragma HLS array_partition variable=SV   type=cyclic factor=8 dim=2
#elif LA_PART == 99
#pragma HLS array_partition variable=Kp_l type=complete dim=2
#pragma HLS array_partition variable=V_l  type=complete dim=2
#pragma HLS array_partition variable=Qp_l type=complete dim=2
#pragma HLS array_partition variable=SV   type=complete dim=2
#elif LA_PART == 16
// Per-array, matched to the dimension each unrolled access varies over:
//   kv  unrolls n -> Kp_l and V_l are banked on dim 1
//   num unrolls d -> Qp_l is banked on dim 2, SV on dim 1
#pragma HLS array_partition variable=Kp_l type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=V_l  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Qp_l type=cyclic factor=16 dim=2
#pragma HLS array_partition variable=SV   type=cyclic factor=16 dim=1
#endif

  load2d_df(Kp, Kp_l);
  load2d_df(V,  V_l);
  load2d_df(Qp, Qp_l);

#if LA_FUSE
  op_kv_ksum_fused(Kp_l, V_l, SV, sK);
#else
  op_kv(Kp_l, V_l, SV);
  op_ksum(Kp_l, sK);
#endif
  op_num(Qp_l, SV, num);
  op_den(Qp_l, sK, den);
  op_inv(den, inv);
  op_out(num, inv, out);
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 2 -- monolithic, inputs used directly as top-level arguments.
// The arrays are interface memories.  Stage 1 v6 showed HLS cannot re-bank
// what it does not own; this is that regime on the real workload, and it is
// the regime a BarrierFlow pool actually lives in.
// ---------------------------------------------------------------------------
#if LA_STRUCT == 2 && !LA_FLAT

void linear_attention(const data_t Kp[LA_N][LA_DF],
                      const data_t V [LA_N][LA_DV],
                      const data_t Qp[LA_N][LA_DF],
                      data_t out[LA_N][LA_DV]) {
#pragma HLS interface mode=ap_memory port=Kp
#pragma HLS interface mode=ap_memory port=V
#pragma HLS interface mode=ap_memory port=Qp
#pragma HLS interface mode=ap_memory port=out
#if LA_PART == 99
#pragma HLS array_partition variable=Kp type=complete dim=2
#pragma HLS array_partition variable=V  type=complete dim=2
#pragma HLS array_partition variable=Qp type=complete dim=2
#endif

  data_t SV [LA_DF][LA_DV];
  data_t num[LA_N][LA_DV];
  data_t sK [LA_DF];
  data_t den[LA_N];
  data_t inv[LA_N];
#if LA_PART == 99
#pragma HLS array_partition variable=SV type=complete dim=2
#endif

  op_kv(Kp, V, SV);
  op_ksum(Kp, sK);
  op_num(Qp, SV, num);
  op_den(Qp, sK, den);
  op_inv(den, inv);
  op_out(num, inv, out);
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 3 -- dataflow, Kp shared by kv and ksum, Qp shared by num and den.
//
// In HLS this is the ONLY way to express "these independent operations run
// concurrently", which is what BarrierFlow's schedule does.  Stage 1 v7/v8/v15
// says it will be refused with [HLS 200-779], and v15 confirmed the documented
// escape hatch (#pragma HLS stable) does not apply.  Measured here on the real
// workload so the refusal is quotable against the actual operator.
// ---------------------------------------------------------------------------
#if LA_STRUCT == 3 && !LA_FLAT

void linear_attention(const data_t Kp[LA_N][LA_DF],
                      const data_t V [LA_N][LA_DV],
                      const data_t Qp[LA_N][LA_DF],
                      data_t out[LA_N][LA_DV]) {
#pragma HLS dataflow
  data_t Kp_l[LA_N][LA_DF];
  data_t V_l [LA_N][LA_DV];
  data_t Qp_l[LA_N][LA_DF];
  data_t SV  [LA_DF][LA_DV];
  data_t num [LA_N][LA_DV];
  data_t sK  [LA_DF];
  data_t den [LA_N];
  data_t inv [LA_N];

  load2d_df(Kp, Kp_l);
  load2d_df(V,  V_l);
  load2d_df(Qp, Qp_l);
  op_kv(Kp_l, V_l, SV);      // reader 1 of Kp_l
  op_ksum(Kp_l, sK);         // reader 2 of Kp_l  -> 200-779
  op_num(Qp_l, SV, num);     // reader 1 of Qp_l
  op_den(Qp_l, sK, den);     // reader 2 of Qp_l  -> 200-779
  op_inv(den, inv);
  op_out(num, inv, out);
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 4 -- dataflow with Kp and Qp duplicated by hand.
//
// The workaround a real user is forced into by 200-779.  The BRAM delta
// against STRUCT 3's intent (and against STRUCT 1) is the price HLS charges
// for the concurrency BarrierFlow schedules directly.  This is the number
// stage 2 exists to produce.
// ---------------------------------------------------------------------------
#if LA_STRUCT == 4 && !LA_FLAT

void linear_attention(const data_t Kp[LA_N][LA_DF],
                      const data_t V [LA_N][LA_DV],
                      const data_t Qp[LA_N][LA_DF],
                      data_t out[LA_N][LA_DV]) {
#pragma HLS dataflow
  data_t Kp_a[LA_N][LA_DF];   // copy for kv
  data_t Kp_b[LA_N][LA_DF];   // copy for ksum   <-- the duplication
  data_t V_l [LA_N][LA_DV];
  data_t Qp_a[LA_N][LA_DF];   // copy for num
  data_t Qp_b[LA_N][LA_DF];   // copy for den    <-- the duplication
  data_t SV  [LA_DF][LA_DV];
  data_t num [LA_N][LA_DV];
  data_t sK  [LA_DF];
  data_t den [LA_N];
  data_t inv [LA_N];
#if LA_PART == 16
#pragma HLS array_partition variable=Kp_a type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Kp_b type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=V_l  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Qp_a type=cyclic factor=16 dim=2
#pragma HLS array_partition variable=Qp_b type=cyclic factor=16 dim=2
#pragma HLS array_partition variable=SV   type=cyclic factor=16 dim=1
#endif

  load2d_df_dup(Kp, Kp_a, Kp_b);
  load2d_df(V, V_l);
  load2d_df_dup(Qp, Qp_a, Qp_b);
  op_kv(Kp_a, V_l, SV);
  op_ksum(Kp_b, sK);
  op_num(Qp_a, SV, num);
  op_den(Qp_b, sK, den);
  op_inv(den, inv);
  op_out(num, inv, out);
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 1 with a FLAT pool layout (variant 12).
//
// Identical arithmetic, but the internal arrays are flat 1D at row pitch
// LA_DF, the way a BarrierFlow pool holds them, so HLS cannot lean on 2D
// dim=2 partitioning.  Asks whether HLS can bank a flat pool by itself --
// the stage 1 v12 question, on the real workload.
// ---------------------------------------------------------------------------
#if LA_FLAT

#define KPL(n, d) Kp_l[(n) * LA_DF + (d)]
#define VL(n, v)  V_l [(n) * LA_DV + (v)]
#define QPL(n, d) Qp_l[(n) * LA_DF + (d)]
#define SVL(d, v) SV  [(d) * LA_DV + (v)]
#define NUML(n, v) num[(n) * LA_DV + (v)]

void linear_attention(const data_t Kp[LA_N][LA_DF],
                      const data_t V [LA_N][LA_DV],
                      const data_t Qp[LA_N][LA_DF],
                      data_t out[LA_N][LA_DV]) {
  data_t Kp_l[LA_N * LA_DF];
  data_t V_l [LA_N * LA_DV];
  data_t Qp_l[LA_N * LA_DF];
  data_t SV  [LA_DF * LA_DV];
  data_t num [LA_N * LA_DV];
  data_t sK  [LA_DF];
  data_t den [LA_N];
  data_t inv [LA_N];

LDF_N:
  for (int n = 0; n < LA_N; n++) {
  LDF_D:
    for (int d = 0; d < LA_DF; d++) {
#pragma HLS pipeline II=1
      KPL(n, d) = Kp[n][d];
      VL(n, d)  = V[n][d];
      QPL(n, d) = Qp[n][d];
    }
  }

KV_D:
  for (int d = 0; d < LA_DF; d++) {
  KV_V:
    for (int v = 0; v < LA_DV; v++) {
      acc_t s = 0;
    KV_N:
      for (int n = 0; n < LA_N; n++) {
#pragma HLS pipeline II=1
        s += (acc_t)(KPL(n, d) * VL(n, v));
      }
      SVL(d, v) = (data_t)s;
    }
  }

KS_D:
  for (int d = 0; d < LA_DF; d++) {
    acc_t s = 0;
  KS_N:
    for (int n = 0; n < LA_N; n++) {
#pragma HLS pipeline II=1
      s += (acc_t)KPL(n, d);
    }
    sK[d] = (data_t)s;
  }

NM_N:
  for (int n = 0; n < LA_N; n++) {
  NM_V:
    for (int v = 0; v < LA_DV; v++) {
      acc_t s = 0;
    NM_D:
      for (int d = 0; d < LA_DF; d++) {
#pragma HLS pipeline II=1
        s += (acc_t)(QPL(n, d) * SVL(d, v));
      }
      NUML(n, v) = (data_t)s;
    }
  }

DN_N:
  for (int n = 0; n < LA_N; n++) {
    acc_t s = 0;
  DN_D:
    for (int d = 0; d < LA_DF; d++) {
#pragma HLS pipeline II=1
      s += (acc_t)(QPL(n, d) * sK[d]);
    }
    den[n] = (data_t)s;
  }

IV_N:
  for (int n = 0; n < LA_N; n++) {
#pragma HLS pipeline II=1
    data_t dv = den[n];
    inv[n] = (dv == (data_t)0) ? (data_t)0 : (data_t)((data_t)1 / dv);
  }

OT_N:
  for (int n = 0; n < LA_N; n++) {
    data_t iv = inv[n];
  OT_V:
    for (int v = 0; v < LA_DV; v++) {
#pragma HLS pipeline II=1
      out[n][v] = (data_t)(NUML(n, v) * iv);
    }
  }
}

#endif  // LA_FLAT
