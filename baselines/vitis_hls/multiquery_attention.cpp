// ============================================================================
// multiquery_attention.cpp -- BarrierFlow HLS baseline, stage 3
//
// See multiquery_attention.h for the operator definition and variant decode.
//
// Method notes, so the source answers the "you wrote it to lose" objection --
// the same discipline stage 2 followed:
//
//  * The arithmetic is IDENTICAL in every variant and at every H.  Only
//    structure and pragmas change.  Diff any two variants and the only
//    differences are #pragma lines and how the arrays are declared.
//  * The loop nests are the canonical triple-loop matmul and the canonical
//    reduction, with the reduction innermost -- the form Xilinx's own examples
//    use, not a hand-tuned rewrite.
//  * Variant 1 (A0) carries NO pragmas at all.  Stage 1 found the naive
//    `cyclic factor=4` was worse than saying nothing, so the empty set is a
//    real contender and is swept like any other.
//  * Variant 6/7 FUSE both forks: kv into ksum, and num_h into den_h per head.
//    That is what an experienced user writes for this operator, and it makes
//    the shared reads disappear by common-subexpression elimination.  It is a
//    genuine threat to the framing, so it is measured rather than omitted.
//  * STRUCT 4 duplicates SV and sK by writing H copies DIRECTLY from the
//    producer, with no intermediate original.  That is the cheaper of the two
//    hand workarounds -- and the one Stream-HLS's own pass performs -- so HLS
//    is given its best shot, not its worst.
//
// Unused head arguments (Qp2/Qp3 at MQ_HEADS=2) are left genuinely unused
// rather than sunk through a dummy read: a fake read would add traffic that
// the H=2 design does not have, and distort the comparison it exists to make.
// ============================================================================

#include "multiquery_attention.h"

// ###########################################################################
// # Ops -- 2D layout (variants 1..11, 13, 14)
// ###########################################################################
#if !MQ_FLAT

// --- kv : SV = Kp^T @ V ----------------------------------------------------
static void op_kv(const data_t Kp[MQ_N][MQ_DF],
                  const data_t V[MQ_N][MQ_DV],
                  data_t SV[MQ_DF][MQ_DV]) {
KV_D:
  for (int d = 0; d < MQ_DF; d++) {
  KV_V:
    for (int v = 0; v < MQ_DV; v++) {
#if MQ_UNROLL
#pragma HLS pipeline II=1
#endif
      acc_t s = 0;
    KV_N:
      for (int n = 0; n < MQ_N; n++) {
#if MQ_UNROLL == 16
#pragma HLS unroll factor=16
#elif MQ_UNROLL == 8
#pragma HLS unroll factor=8
#elif MQ_PIPE
#pragma HLS pipeline II=1
#endif
        s += (acc_t)(Kp[n][d] * V[n][v]);
      }
      SV[d][v] = (data_t)s;
    }
  }
}

// --- ksum : sK = sum(Kp, axis=0) -------------------------------------------
static void op_ksum(const data_t Kp[MQ_N][MQ_DF], data_t sK[MQ_DF]) {
KS_D:
  for (int d = 0; d < MQ_DF; d++) {
    acc_t s = 0;
  KS_N:
    for (int n = 0; n < MQ_N; n++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      s += (acc_t)Kp[n][d];
    }
    sK[d] = (data_t)s;
  }
}

// --- kv and ksum fused: what an experienced user writes for THIS operator ---
static void op_kv_ksum_fused(const data_t Kp[MQ_N][MQ_DF],
                             const data_t V[MQ_N][MQ_DV],
                             data_t SV[MQ_DF][MQ_DV],
                             data_t sK[MQ_DF]) {
KVS_D:
  for (int d = 0; d < MQ_DF; d++) {
    acc_t sk = 0;
  KVS_V:
    for (int v = 0; v < MQ_DV; v++) {
      acc_t s = 0;
    KVS_N:
      for (int n = 0; n < MQ_N; n++) {
#if MQ_PIPE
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

// --- num_h : num = Qp_h @ SV -----------------------------------------------
static void op_num(const data_t Qp[MQ_N][MQ_DF],
                   const data_t SV[MQ_DF][MQ_DV],
                   data_t num[MQ_N][MQ_DV]) {
NM_N:
  for (int n = 0; n < MQ_N; n++) {
  NM_V:
    for (int v = 0; v < MQ_DV; v++) {
#if MQ_UNROLL
#pragma HLS pipeline II=1
#endif
      acc_t s = 0;
    NM_D:
      for (int d = 0; d < MQ_DF; d++) {
#if MQ_UNROLL == 16
#pragma HLS unroll factor=16
#elif MQ_UNROLL == 8
#pragma HLS unroll factor=8
#elif MQ_PIPE
#pragma HLS pipeline II=1
#endif
        s += (acc_t)(Qp[n][d] * SV[d][v]);
      }
      num[n][v] = (data_t)s;
    }
  }
}

// --- den_h : den = Qp_h @ sK -----------------------------------------------
static void op_den(const data_t Qp[MQ_N][MQ_DF],
                   const data_t sK[MQ_DF],
                   data_t den[MQ_N]) {
DN_N:
  for (int n = 0; n < MQ_N; n++) {
    acc_t s = 0;
  DN_D:
    for (int d = 0; d < MQ_DF; d++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      s += (acc_t)(Qp[n][d] * sK[d]);
    }
    den[n] = (data_t)s;
  }
}

// --- num_h and den_h fused: one pass over Qp_h, SV and sK per head ---------
static void op_num_den_fused(const data_t Qp[MQ_N][MQ_DF],
                             const data_t SV[MQ_DF][MQ_DV],
                             const data_t sK[MQ_DF],
                             data_t num[MQ_N][MQ_DV],
                             data_t den[MQ_N]) {
NDF_N:
  for (int n = 0; n < MQ_N; n++) {
    acc_t sd = 0;
  NDF_V:
    for (int v = 0; v < MQ_DV; v++) {
      acc_t s = 0;
    NDF_D:
      for (int d = 0; d < MQ_DF; d++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
        data_t q = Qp[n][d];
        s += (acc_t)(q * SV[d][v]);
        if (v == 0) sd += (acc_t)(q * sK[d]);   // rides the same load of Qp
      }
      num[n][v] = (data_t)s;
    }
    den[n] = (data_t)sd;
  }
}

// --- inv_h : inv = 1/den ---------------------------------------------------
static void op_inv(const data_t den[MQ_N], data_t inv[MQ_N]) {
IV_N:
  for (int n = 0; n < MQ_N; n++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
    data_t d = den[n];
    inv[n] = (d == (data_t)0) ? (data_t)0 : (data_t)((data_t)1 / d);
  }
}

// --- acc_h : acc = num * inv (broadcast over v) ----------------------------
static void op_acc(const data_t num[MQ_N][MQ_DV],
                   const data_t inv[MQ_N],
                   data_t acc[MQ_N][MQ_DV]) {
AC_N:
  for (int n = 0; n < MQ_N; n++) {
    data_t iv = inv[n];
  AC_V:
    for (int v = 0; v < MQ_DV; v++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      acc[n][v] = (data_t)(num[n][v] * iv);
    }
  }
}

// --- proj : elementwise add of two heads' accumulators ---------------------
static void op_add2(const data_t a[MQ_N][MQ_DV],
                    const data_t b[MQ_N][MQ_DV],
                    data_t o[MQ_N][MQ_DV]) {
AD_N:
  for (int n = 0; n < MQ_N; n++) {
  AD_V:
    for (int v = 0; v < MQ_DV; v++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      o[n][v] = (data_t)(a[n][v] + b[n][v]);
    }
  }
}

// --- proj for H==1: a straight copy, so `out` is written by one process ----
static void op_copy2d(const data_t a[MQ_N][MQ_DV], data_t o[MQ_N][MQ_DV]) {
CP_N:
  for (int n = 0; n < MQ_N; n++) {
  CP_V:
    for (int v = 0; v < MQ_DV; v++) {
#pragma HLS pipeline II=1
      o[n][v] = a[n][v];
    }
  }
}

// --- load helpers, used by the local-copy and dataflow structures ----------
static void load2d_df(const data_t src[MQ_N][MQ_DF], data_t dst[MQ_N][MQ_DF]) {
LD_N:
  for (int n = 0; n < MQ_N; n++) {
  LD_D:
    for (int d = 0; d < MQ_DF; d++) {
#pragma HLS pipeline II=1
      dst[n][d] = src[n][d];
    }
  }
}

#if MQ_STRUCT == 3 || MQ_STRUCT == 4
// ---------------------------------------------------------------------------
// Two-way fork of one input.  Needed by BOTH dataflow structures, because
// within a single head Qp_h is read by num_h AND den_h -- under DATAFLOW that
// is two readers of one array and Vitis HLS refuses it ([HLS 200-779]),
// exactly as it refuses the H-way sharing of SV.  Stage 2 hit the same thing
// on linear attention and resolved it the same way.
// ---------------------------------------------------------------------------
static void load2d_df_dup2(const data_t src[MQ_N][MQ_DF],
                           data_t a[MQ_N][MQ_DF], data_t b[MQ_N][MQ_DF]) {
LDD_N:
  for (int n = 0; n < MQ_N; n++) {
  LDD_D:
    for (int d = 0; d < MQ_DF; d++) {
#pragma HLS pipeline II=1
      data_t x = src[n][d];
      a[n][d] = x;
      b[n][d] = x;
    }
  }
}

#endif  // MQ_STRUCT == 3 || 4

#if MQ_STRUCT == 4
// ---------------------------------------------------------------------------
// The H-way duplication, done the cheap way.
//
// kv writes H copies of SV directly from the reduction -- no original SV is
// materialized, so this costs H*|SV| rather than (H+1)*|SV|.  That is exactly
// the transformation Stream-HLS's SingleStoreMultipleLoads performs (duplicate
// the producing store, erase the original), and it is cheaper than HIDA's
// copy-after-produce.  HLS gets the better of the two.
// ---------------------------------------------------------------------------
static void op_kv_dup(const data_t Kp[MQ_N][MQ_DF],
                      const data_t V[MQ_N][MQ_DV],
                      data_t SV0[MQ_DF][MQ_DV]
#if MQ_HEADS >= 2
                      , data_t SV1[MQ_DF][MQ_DV]
#endif
#if MQ_HEADS >= 3
                      , data_t SV2[MQ_DF][MQ_DV]
#endif
#if MQ_HEADS >= 4
                      , data_t SV3[MQ_DF][MQ_DV]
#endif
                      ) {
KVD_D:
  for (int d = 0; d < MQ_DF; d++) {
  KVD_V:
    for (int v = 0; v < MQ_DV; v++) {
#if MQ_UNROLL
#pragma HLS pipeline II=1
#endif
      acc_t s = 0;
    KVD_N:
      for (int n = 0; n < MQ_N; n++) {
#if MQ_UNROLL == 16
#pragma HLS unroll factor=16
#elif MQ_UNROLL == 8
#pragma HLS unroll factor=8
#elif MQ_PIPE
#pragma HLS pipeline II=1
#endif
        s += (acc_t)(Kp[n][d] * V[n][v]);
      }
      data_t x = (data_t)s;
      SV0[d][v] = x;                 // one store per reader -- the duplication
#if MQ_HEADS >= 2
      SV1[d][v] = x;
#endif
#if MQ_HEADS >= 3
      SV2[d][v] = x;
#endif
#if MQ_HEADS >= 4
      SV3[d][v] = x;
#endif
    }
  }
}

static void op_ksum_dup(const data_t Kp[MQ_N][MQ_DF],
                        data_t sK0[MQ_DF]
#if MQ_HEADS >= 2
                        , data_t sK1[MQ_DF]
#endif
#if MQ_HEADS >= 3
                        , data_t sK2[MQ_DF]
#endif
#if MQ_HEADS >= 4
                        , data_t sK3[MQ_DF]
#endif
                        ) {
KSD_D:
  for (int d = 0; d < MQ_DF; d++) {
    acc_t s = 0;
  KSD_N:
    for (int n = 0; n < MQ_N; n++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      s += (acc_t)Kp[n][d];
    }
    data_t x = (data_t)s;
    sK0[d] = x;
#if MQ_HEADS >= 2
    sK1[d] = x;
#endif
#if MQ_HEADS >= 3
    sK2[d] = x;
#endif
#if MQ_HEADS >= 4
    sK3[d] = x;
#endif
  }
}
#endif  // MQ_STRUCT == 4

#endif  // !MQ_FLAT

// ###########################################################################
// # Partition pragma blocks, factored so every struct applies the same rule
// ###########################################################################
// (expanded inline per struct below -- the preprocessor cannot parameterise a
//  pragma over a variable name, so these are written out)

// ###########################################################################
// # Top level
// ###########################################################################

// ---------------------------------------------------------------------------
// STRUCT 1 -- monolithic, inputs copied into local arrays.
// HLS owns every internal array and may re-bank it freely.  This is HLS at
// its best and it is the fair headline baseline.
// ---------------------------------------------------------------------------
#if MQ_STRUCT == 1 && !MQ_FLAT

void multiquery_attention(const data_t Kp [MQ_N][MQ_DF],
                          const data_t V  [MQ_N][MQ_DV],
                          const data_t Qp0[MQ_N][MQ_DF],
                          const data_t Qp1[MQ_N][MQ_DF],
                          const data_t Qp2[MQ_N][MQ_DF],
                          const data_t Qp3[MQ_N][MQ_DF],
                          data_t out[MQ_N][MQ_DV]) {
  data_t Kp_l[MQ_N][MQ_DF];
  data_t V_l [MQ_N][MQ_DV];
  data_t SV  [MQ_DF][MQ_DV];
  data_t sK  [MQ_DF];
  data_t Q_l [MQ_HEADS][MQ_N][MQ_DF];
  data_t num [MQ_HEADS][MQ_N][MQ_DV];
  data_t den [MQ_HEADS][MQ_N];
  data_t inv [MQ_HEADS][MQ_N];
  data_t acc [MQ_HEADS][MQ_N][MQ_DV];
#if MQ_PART == 4
#pragma HLS array_partition variable=Kp_l type=cyclic factor=4 dim=2
#pragma HLS array_partition variable=V_l  type=cyclic factor=4 dim=2
#pragma HLS array_partition variable=SV   type=cyclic factor=4 dim=2
#pragma HLS array_partition variable=Q_l  type=cyclic factor=4 dim=3
#elif MQ_PART == 99
#pragma HLS array_partition variable=Kp_l type=complete dim=2
#pragma HLS array_partition variable=V_l  type=complete dim=2
#pragma HLS array_partition variable=SV   type=complete dim=2
#pragma HLS array_partition variable=Q_l  type=complete dim=3
#elif MQ_PART == 16
// Per-array, matched to the dimension each unrolled access varies over:
//   kv  unrolls n -> Kp_l and V_l are banked on dim 1
//   num unrolls d -> Q_l is banked on its d dim (3), SV on dim 1
#pragma HLS array_partition variable=Kp_l type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=V_l  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=SV   type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Q_l  type=cyclic factor=16 dim=3
#endif

  load2d_df(Kp, Kp_l);
  load2d_df(V,  V_l);
  load2d_df(Qp0, Q_l[0]);
#if MQ_HEADS >= 2
  load2d_df(Qp1, Q_l[1]);
#endif
#if MQ_HEADS >= 3
  load2d_df(Qp2, Q_l[2]);
#endif
#if MQ_HEADS >= 4
  load2d_df(Qp3, Q_l[3]);
#endif

#if MQ_FUSE
  op_kv_ksum_fused(Kp_l, V_l, SV, sK);
#else
  op_kv(Kp_l, V_l, SV);
  op_ksum(Kp_l, sK);
#endif

HEADS:
  for (int h = 0; h < MQ_HEADS; h++) {
#pragma HLS unroll
#if MQ_FUSE
    op_num_den_fused(Q_l[h], SV, sK, num[h], den[h]);
#else
    op_num(Q_l[h], SV, num[h]);     // reader h of SV
    op_den(Q_l[h], sK, den[h]);     // reader h of sK
#endif
    op_inv(den[h], inv[h]);
    op_acc(num[h], inv[h], acc[h]);
  }

#if MQ_HEADS == 1
  op_copy2d(acc[0], out);
#else
  data_t psum[MQ_N][MQ_DV];
  op_add2(acc[0], acc[1], psum);
#if MQ_HEADS == 2
  op_copy2d(psum, out);
#elif MQ_HEADS == 3
  data_t psum2[MQ_N][MQ_DV];
  op_add2(psum, acc[2], psum2);
  op_copy2d(psum2, out);
#else
  data_t psum2[MQ_N][MQ_DV];
  data_t psum3[MQ_N][MQ_DV];
  op_add2(psum, acc[2], psum2);
  op_add2(psum2, acc[3], psum3);
  op_copy2d(psum3, out);
#endif
#endif
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 2 -- monolithic, inputs used directly as top-level arguments.
// The arrays are interface memories.  Stage 1 v6 showed HLS cannot re-bank
// what it does not own; this is that regime on the H-way workload, and it is
// the regime a BarrierFlow pool actually lives in.
// ---------------------------------------------------------------------------
#if MQ_STRUCT == 2 && !MQ_FLAT

void multiquery_attention(const data_t Kp [MQ_N][MQ_DF],
                          const data_t V  [MQ_N][MQ_DV],
                          const data_t Qp0[MQ_N][MQ_DF],
                          const data_t Qp1[MQ_N][MQ_DF],
                          const data_t Qp2[MQ_N][MQ_DF],
                          const data_t Qp3[MQ_N][MQ_DF],
                          data_t out[MQ_N][MQ_DV]) {
#pragma HLS interface mode=ap_memory port=Kp
#pragma HLS interface mode=ap_memory port=V
#pragma HLS interface mode=ap_memory port=Qp0
#pragma HLS interface mode=ap_memory port=Qp1
#pragma HLS interface mode=ap_memory port=Qp2
#pragma HLS interface mode=ap_memory port=Qp3
#pragma HLS interface mode=ap_memory port=out
#if MQ_PART == 99
#pragma HLS array_partition variable=Kp  type=complete dim=2
#pragma HLS array_partition variable=V   type=complete dim=2
#pragma HLS array_partition variable=Qp0 type=complete dim=2
#pragma HLS array_partition variable=Qp1 type=complete dim=2
#endif

  data_t SV [MQ_DF][MQ_DV];
  data_t sK [MQ_DF];
  data_t num[MQ_HEADS][MQ_N][MQ_DV];
  data_t den[MQ_HEADS][MQ_N];
  data_t inv[MQ_HEADS][MQ_N];
  data_t acc[MQ_HEADS][MQ_N][MQ_DV];
#if MQ_PART == 99
#pragma HLS array_partition variable=SV type=complete dim=2
#endif

  op_kv(Kp, V, SV);
  op_ksum(Kp, sK);

  op_num(Qp0, SV, num[0]);
  op_den(Qp0, sK, den[0]);
  op_inv(den[0], inv[0]);
  op_acc(num[0], inv[0], acc[0]);
#if MQ_HEADS >= 2
  op_num(Qp1, SV, num[1]);
  op_den(Qp1, sK, den[1]);
  op_inv(den[1], inv[1]);
  op_acc(num[1], inv[1], acc[1]);
#endif
#if MQ_HEADS >= 3
  op_num(Qp2, SV, num[2]);
  op_den(Qp2, sK, den[2]);
  op_inv(den[2], inv[2]);
  op_acc(num[2], inv[2], acc[2]);
#endif
#if MQ_HEADS >= 4
  op_num(Qp3, SV, num[3]);
  op_den(Qp3, sK, den[3]);
  op_inv(den[3], inv[3]);
  op_acc(num[3], inv[3], acc[3]);
#endif

#if MQ_HEADS == 1
  op_copy2d(acc[0], out);
#else
  data_t psum[MQ_N][MQ_DV];
  op_add2(acc[0], acc[1], psum);
#if MQ_HEADS == 2
  op_copy2d(psum, out);
#elif MQ_HEADS == 3
  data_t psum2[MQ_N][MQ_DV];
  op_add2(psum, acc[2], psum2);
  op_copy2d(psum2, out);
#else
  data_t psum2[MQ_N][MQ_DV];
  data_t psum3[MQ_N][MQ_DV];
  op_add2(psum, acc[2], psum2);
  op_add2(psum2, acc[3], psum3);
  op_copy2d(psum3, out);
#endif
#endif
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 3 -- dataflow, SV and sK SHARED by all H heads.
//
// In HLS this is the only way to express "these independent heads run
// concurrently", which is what BarrierFlow's schedule does.  Stage 2 v10
// showed the 2-way version is refused with [HLS 200-779]; this is the H-way
// version, and the message should now name SV, the tensor H heads read.
//
// The expected outcome is a refusal, not a number.  That refusal IS the
// result: it is the mechanism HIDA and Stream-HLS work around by duplicating,
// measured on the operator where the duplication is H-fold.
// ---------------------------------------------------------------------------
#if MQ_STRUCT == 3 && !MQ_FLAT

void multiquery_attention(const data_t Kp [MQ_N][MQ_DF],
                          const data_t V  [MQ_N][MQ_DV],
                          const data_t Qp0[MQ_N][MQ_DF],
                          const data_t Qp1[MQ_N][MQ_DF],
                          const data_t Qp2[MQ_N][MQ_DF],
                          const data_t Qp3[MQ_N][MQ_DF],
                          data_t out[MQ_N][MQ_DV]) {
#pragma HLS dataflow
  data_t Kp_a[MQ_N][MQ_DF], Kp_b[MQ_N][MQ_DF];
  data_t V_l [MQ_N][MQ_DV];
  data_t SV  [MQ_DF][MQ_DV];   // <-- shared by all H heads: the violation
  data_t sK  [MQ_DF];          // <-- shared by all H heads: the violation
  data_t Q0_a[MQ_N][MQ_DF], Q0_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num0[MQ_N][MQ_DV], den0[MQ_N], inv0[MQ_N], acc0[MQ_N][MQ_DV];
#if MQ_HEADS >= 2
  data_t Q1_a[MQ_N][MQ_DF], Q1_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num1[MQ_N][MQ_DV], den1[MQ_N], inv1[MQ_N], acc1[MQ_N][MQ_DV];
#endif
#if MQ_HEADS >= 3
  data_t Q2_a[MQ_N][MQ_DF], Q2_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num2[MQ_N][MQ_DV], den2[MQ_N], inv2[MQ_N], acc2[MQ_N][MQ_DV];
#endif
#if MQ_HEADS >= 4
  data_t Q3_a[MQ_N][MQ_DF], Q3_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num3[MQ_N][MQ_DV], den3[MQ_N], inv3[MQ_N], acc3[MQ_N][MQ_DV];
#endif

  // Kp is forked here so that the ONLY multiply-read arrays left in this
  // variant are SV and sK -- the H-way ones.  Without this the refusal names
  // Kp_l and every Q as well, and the message stops being quotable evidence
  // about the H-way fork specifically.
  load2d_df_dup2(Kp, Kp_a, Kp_b);
  load2d_df(V,  V_l);
  op_kv(Kp_a, V_l, SV);        // SV: written once, read by ALL H heads
  op_ksum(Kp_b, sK);           // sK: written once, read by ALL H heads

  load2d_df_dup2(Qp0, Q0_a, Q0_b);
  op_num(Q0_a, SV, num0);        // reader 1 of SV
  op_den(Q0_b, sK, den0);        // reader 1 of sK
  op_inv(den0, inv0);
  op_acc(num0, inv0, acc0);
#if MQ_HEADS >= 2
  load2d_df_dup2(Qp1, Q1_a, Q1_b);
  op_num(Q1_a, SV, num1);        // reader 2 of SV  -> 200-779
  op_den(Q1_b, sK, den1);        // reader 2 of sK  -> 200-779
  op_inv(den1, inv1);
  op_acc(num1, inv1, acc1);
#endif
#if MQ_HEADS >= 3
  load2d_df_dup2(Qp2, Q2_a, Q2_b);
  op_num(Q2_a, SV, num2);        // reader 3 of SV
  op_den(Q2_b, sK, den2);
  op_inv(den2, inv2);
  op_acc(num2, inv2, acc2);
#endif
#if MQ_HEADS >= 4
  load2d_df_dup2(Qp3, Q3_a, Q3_b);
  op_num(Q3_a, SV, num3);        // reader 4 of SV
  op_den(Q3_b, sK, den3);
  op_inv(den3, inv3);
  op_acc(num3, inv3, acc3);
#endif

#if MQ_HEADS == 1
  op_copy2d(acc0, out);
#elif MQ_HEADS == 2
  op_add2(acc0, acc1, out);
#elif MQ_HEADS == 3
  data_t psum[MQ_N][MQ_DV];
  op_add2(acc0, acc1, psum);
  op_add2(psum, acc2, out);
#else
  data_t psum[MQ_N][MQ_DV];
  data_t psum2[MQ_N][MQ_DV];
  op_add2(acc0, acc1, psum);
  op_add2(psum, acc2, psum2);
  op_add2(psum2, acc3, out);
#endif
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 4 -- dataflow with SV and sK duplicated H ways by hand.
//
// The workaround a real user is forced into by 200-779, and the mechanism both
// neighbouring compilers apply automatically and unpriced.  The BRAM delta
// against STRUCT 1 is the price of H-way concurrency, and how that delta moves
// from H=2 to H=4 is what stage 3 exists to measure.
//
// Kp_l is also forked, because kv and ksum still both read it -- but that is
// the 2-way cost stage 2 already measured.  The H-way cost is SV and sK.
// ---------------------------------------------------------------------------
#if MQ_STRUCT == 4 && !MQ_FLAT

void multiquery_attention(const data_t Kp [MQ_N][MQ_DF],
                          const data_t V  [MQ_N][MQ_DV],
                          const data_t Qp0[MQ_N][MQ_DF],
                          const data_t Qp1[MQ_N][MQ_DF],
                          const data_t Qp2[MQ_N][MQ_DF],
                          const data_t Qp3[MQ_N][MQ_DF],
                          data_t out[MQ_N][MQ_DV]) {
#pragma HLS dataflow
  data_t Kp_a[MQ_N][MQ_DF];   // copy for kv
  data_t Kp_b[MQ_N][MQ_DF];   // copy for ksum    <-- the 2-way duplication
  data_t V_l [MQ_N][MQ_DV];

  data_t SV0[MQ_DF][MQ_DV], sK0[MQ_DF];   // <-- the H-way duplication
  data_t Q0_a[MQ_N][MQ_DF], Q0_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num0[MQ_N][MQ_DV], den0[MQ_N], inv0[MQ_N], acc0[MQ_N][MQ_DV];
#if MQ_HEADS >= 2
  data_t SV1[MQ_DF][MQ_DV], sK1[MQ_DF];
  data_t Q1_a[MQ_N][MQ_DF], Q1_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num1[MQ_N][MQ_DV], den1[MQ_N], inv1[MQ_N], acc1[MQ_N][MQ_DV];
#endif
#if MQ_HEADS >= 3
  data_t SV2[MQ_DF][MQ_DV], sK2[MQ_DF];
  data_t Q2_a[MQ_N][MQ_DF], Q2_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num2[MQ_N][MQ_DV], den2[MQ_N], inv2[MQ_N], acc2[MQ_N][MQ_DV];
#endif
#if MQ_HEADS >= 4
  data_t SV3[MQ_DF][MQ_DV], sK3[MQ_DF];
  data_t Q3_a[MQ_N][MQ_DF], Q3_b[MQ_N][MQ_DF];   // num_h and den_h each need their own
  data_t num3[MQ_N][MQ_DV], den3[MQ_N], inv3[MQ_N], acc3[MQ_N][MQ_DV];
#endif
#if MQ_PART == 16
#pragma HLS array_partition variable=Kp_a type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Kp_b type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=V_l  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=SV0  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Q0   type=cyclic factor=16 dim=2
#if MQ_HEADS >= 2
#pragma HLS array_partition variable=SV1  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Q1   type=cyclic factor=16 dim=2
#endif
#if MQ_HEADS >= 3
#pragma HLS array_partition variable=SV2  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Q2   type=cyclic factor=16 dim=2
#endif
#if MQ_HEADS >= 4
#pragma HLS array_partition variable=SV3  type=cyclic factor=16 dim=1
#pragma HLS array_partition variable=Q3   type=cyclic factor=16 dim=2
#endif
#endif

  load2d_df_dup2(Kp, Kp_a, Kp_b);
  load2d_df(V, V_l);

  op_kv_dup(Kp_a, V_l, SV0
#if MQ_HEADS >= 2
            , SV1
#endif
#if MQ_HEADS >= 3
            , SV2
#endif
#if MQ_HEADS >= 4
            , SV3
#endif
            );
  op_ksum_dup(Kp_b, sK0
#if MQ_HEADS >= 2
              , sK1
#endif
#if MQ_HEADS >= 3
              , sK2
#endif
#if MQ_HEADS >= 4
              , sK3
#endif
              );

  load2d_df_dup2(Qp0, Q0_a, Q0_b);
  op_num(Q0_a, SV0, num0);
  op_den(Q0_b, sK0, den0);
  op_inv(den0, inv0);
  op_acc(num0, inv0, acc0);
#if MQ_HEADS >= 2
  load2d_df_dup2(Qp1, Q1_a, Q1_b);
  op_num(Q1_a, SV1, num1);
  op_den(Q1_b, sK1, den1);
  op_inv(den1, inv1);
  op_acc(num1, inv1, acc1);
#endif
#if MQ_HEADS >= 3
  load2d_df_dup2(Qp2, Q2_a, Q2_b);
  op_num(Q2_a, SV2, num2);
  op_den(Q2_b, sK2, den2);
  op_inv(den2, inv2);
  op_acc(num2, inv2, acc2);
#endif
#if MQ_HEADS >= 4
  load2d_df_dup2(Qp3, Q3_a, Q3_b);
  op_num(Q3_a, SV3, num3);
  op_den(Q3_b, sK3, den3);
  op_inv(den3, inv3);
  op_acc(num3, inv3, acc3);
#endif

#if MQ_HEADS == 1
  op_copy2d(acc0, out);
#elif MQ_HEADS == 2
  op_add2(acc0, acc1, out);
#elif MQ_HEADS == 3
  data_t psum[MQ_N][MQ_DV];
  op_add2(acc0, acc1, psum);
  op_add2(psum, acc2, out);
#else
  data_t psum[MQ_N][MQ_DV];
  data_t psum2[MQ_N][MQ_DV];
  op_add2(acc0, acc1, psum);
  op_add2(psum, acc2, psum2);
  op_add2(psum2, acc3, out);
#endif
}

#endif

// ---------------------------------------------------------------------------
// STRUCT 1 with a FLAT pool layout (variant 12).
//
// Identical arithmetic, but the internal arrays are flat 1D at row pitch
// MQ_DF / MQ_DV, the way a BarrierFlow pool holds them, so HLS cannot lean on
// 2D dim=2 partitioning.  Asks whether HLS can bank a flat pool by itself.
// ---------------------------------------------------------------------------
#if MQ_FLAT

#define KPL(n, d)   Kp_l[(n) * MQ_DF + (d)]
#define VL(n, v)    V_l [(n) * MQ_DV + (v)]
#define QL(h, n, d) Q_l [((h) * MQ_N + (n)) * MQ_DF + (d)]
#define SVL(d, v)   SV  [(d) * MQ_DV + (v)]
#define NUML(h,n,v) num [((h) * MQ_N + (n)) * MQ_DV + (v)]
#define ACCL(h,n,v) acc [((h) * MQ_N + (n)) * MQ_DV + (v)]

void multiquery_attention(const data_t Kp [MQ_N][MQ_DF],
                          const data_t V  [MQ_N][MQ_DV],
                          const data_t Qp0[MQ_N][MQ_DF],
                          const data_t Qp1[MQ_N][MQ_DF],
                          const data_t Qp2[MQ_N][MQ_DF],
                          const data_t Qp3[MQ_N][MQ_DF],
                          data_t out[MQ_N][MQ_DV]) {
  data_t Kp_l[MQ_N * MQ_DF];
  data_t V_l [MQ_N * MQ_DV];
  data_t Q_l [MQ_HEADS * MQ_N * MQ_DF];
  data_t SV  [MQ_DF * MQ_DV];
  data_t sK  [MQ_DF];
  data_t num [MQ_HEADS * MQ_N * MQ_DV];
  data_t acc [MQ_HEADS * MQ_N * MQ_DV];
  data_t den [MQ_HEADS * MQ_N];
  data_t inv [MQ_HEADS * MQ_N];

FL_LD_K:
  for (int n = 0; n < MQ_N; n++)
    for (int d = 0; d < MQ_DF; d++) {
#pragma HLS pipeline II=1
      KPL(n, d) = Kp[n][d];
      VL(n, d)  = V[n][d];
    }
FL_LD_Q:
  for (int n = 0; n < MQ_N; n++)
    for (int d = 0; d < MQ_DF; d++) {
#pragma HLS pipeline II=1
      QL(0, n, d) = Qp0[n][d];
#if MQ_HEADS >= 2
      QL(1, n, d) = Qp1[n][d];
#endif
#if MQ_HEADS >= 3
      QL(2, n, d) = Qp2[n][d];
#endif
#if MQ_HEADS >= 4
      QL(3, n, d) = Qp3[n][d];
#endif
    }

FL_KV_D:
  for (int d = 0; d < MQ_DF; d++) {
    acc_t sk = 0;
    for (int v = 0; v < MQ_DV; v++) {
      acc_t s = 0;
      for (int n = 0; n < MQ_N; n++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
        data_t k = KPL(n, d);
        s += (acc_t)(k * VL(n, v));
        if (v == 0) sk += (acc_t)k;
      }
      SVL(d, v) = (data_t)s;
    }
    sK[d] = (data_t)sk;
  }

FL_HEAD:
  for (int h = 0; h < MQ_HEADS; h++) {
#pragma HLS unroll
  FL_N:
    for (int n = 0; n < MQ_N; n++) {
      acc_t sd = 0;
      for (int v = 0; v < MQ_DV; v++) {
        acc_t s = 0;
        for (int d = 0; d < MQ_DF; d++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
          data_t q = QL(h, n, d);
          s += (acc_t)(q * SVL(d, v));
          if (v == 0) sd += (acc_t)(q * sK[d]);
        }
        NUML(h, n, v) = (data_t)s;
      }
      den[h * MQ_N + n] = (data_t)sd;
    }
  FL_INV:
    for (int n = 0; n < MQ_N; n++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      data_t dv = den[h * MQ_N + n];
      inv[h * MQ_N + n] = (dv == (data_t)0) ? (data_t)0 : (data_t)((data_t)1 / dv);
    }
  FL_ACC:
    for (int n = 0; n < MQ_N; n++) {
      data_t iv = inv[h * MQ_N + n];
      for (int v = 0; v < MQ_DV; v++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
        ACCL(h, n, v) = (data_t)(NUML(h, n, v) * iv);
      }
    }
  }

FL_PROJ_N:
  for (int n = 0; n < MQ_N; n++)
    for (int v = 0; v < MQ_DV; v++) {
#if MQ_PIPE
#pragma HLS pipeline II=1
#endif
      acc_t s = 0;
      for (int h = 0; h < MQ_HEADS; h++) s += (acc_t)ACCL(h, n, v);
      out[n][v] = (data_t)s;
    }
}

#endif
