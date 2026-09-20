// ============================================================================
// probe_shared_read.cpp  --  BarrierFlow HLS baseline, stage 1
//
// Question: does Vitis HLS reason about memory port realizability when more
// than one operation reads the same array in the same cycle?
//
// One source, eleven variants, selected with -DPROBE_V=<n>.  Top function is
// always `probe`, so one TCL loop can synthesize them all.
//
// Element type is plain 32-bit int rather than ap_fixed<32,16>.  The widths
// are identical, so BRAM figures carry over, and integer add keeps the
// achieved II a function of memory ports alone rather than of arithmetic
// latency.  Three independent accumulators, not one, for the same reason.
//
//   v  | array        | reads/cycle | pragma                | asks
//  ----+--------------+-------------+-----------------------+---------------------------
//   1  | local BRAM   | 1           | pipeline II=1         | control
//   2  | local BRAM   | 2           | pipeline II=1         | are both BRAM ports used?
//   3  | local BRAM   | 3           | pipeline II=1         | CORE PROBE: replicate / serialize / refuse
//   4  | local BRAM   | 3           | + cyclic factor=4     | does the naive partition help?  (it cannot:
//      |              |             |                       |  1024 % 4 == 2048 % 4 == 0, one bank)
//   5  | local BRAM   | 3           | + cyclic factor=3     | does the correct partition help, at what cost?
//   6  | argument     | 3           | pipeline II=1         | interface array: replication impossible
//   7  | argument     | 3 processes | dataflow              | concurrent ops on one physical memory
//   8  | local BRAM   | 3 processes | dataflow              | multi-reader internal array
//   9  | local, p=64  | 4           | cyclic factor=4       | claim 2: transposed read, power-of-two pitch
//  10  | local, p=65  | 4           | cyclic factor=4       | claim 2: same read, padded pitch
//  11  | local, p=64  | 4           | cyclic factor=4       | control: same pragma, row-major direction
// ============================================================================

#ifndef PROBE_V
#define PROBE_V 3
#endif

typedef int       elem_t;   // 32 bits, same width as ap_fixed<32,16>
typedef long long acc_t;    // 64-bit accumulator, no overflow bookkeeping

#define NA   3072           // 3072 x 32b = 96 Kb = 6 x BRAM18 unreplicated
#define NIT  1024           // iterations of the measured loop
#define OFF1 1024
#define OFF2 2048

// ---------------------------------------------------------------------------
// Group A -- variants 1..6: one pipelined loop, 1 to 3 reads of one array
// ---------------------------------------------------------------------------
#if PROBE_V >= 1 && PROBE_V <= 6

#if PROBE_V == 6
// A is a top-level argument, so it is an interface memory.  HLS cannot
// replicate it even if it wants to; serialization is the only way out.
void probe(const elem_t A[NA], acc_t *out) {
#pragma HLS interface mode=ap_memory port=A
#pragma HLS bind_storage variable=A type=ram_t2p impl=bram
#else
void probe(const elem_t in[NA], acc_t *out) {
  elem_t A[NA];
#pragma HLS bind_storage variable=A type=ram_t2p impl=bram
#if PROBE_V == 4
#pragma HLS array_partition variable=A type=cyclic factor=4
#endif
#if PROBE_V == 5
#pragma HLS array_partition variable=A type=cyclic factor=3
#endif
FILL:
  for (int i = 0; i < NA; i++) {
#pragma HLS pipeline II=1
    A[i] = in[i];
  }
#endif

  acc_t s0 = 0, s1 = 0, s2 = 0;
MAIN:
  for (int i = 0; i < NIT; i++) {
#pragma HLS pipeline II=1
    s0 += (acc_t)A[i];
#if PROBE_V >= 2
    s1 += (acc_t)A[i + OFF1];
#endif
#if PROBE_V >= 3
    s2 += (acc_t)A[i + OFF2];
#endif
  }
  *out = s0 + s1 + s2;
}

#endif  // group A

// ---------------------------------------------------------------------------
// Group B -- variants 7,8: three genuinely concurrent processes, one array.
// This is the shape of BarrierFlow's G_P: independent operations that
// dependence analysis says may overlap, sharing one memory's ports.
// ---------------------------------------------------------------------------
#if PROBE_V == 7 || PROBE_V == 8 || PROBE_V == 15

static void rd0(const elem_t A[NA], acc_t *o) {
  acc_t s = 0;
R0:
  for (int i = 0; i < NIT; i++) {
#pragma HLS pipeline II=1
    s += (acc_t)A[i];
  }
  *o = s;
}

static void rd1(const elem_t A[NA], acc_t *o) {
  acc_t s = 0;
R1:
  for (int i = 0; i < NIT; i++) {
#pragma HLS pipeline II=1
    s += (acc_t)A[i + OFF1];
  }
  *o = s;
}

static void rd2(const elem_t A[NA], acc_t *o) {
  acc_t s = 0;
R2:
  for (int i = 0; i < NIT; i++) {
#pragma HLS pipeline II=1
    s += (acc_t)A[i + OFF2];
  }
  *o = s;
}

static void comb(acc_t a, acc_t b, acc_t c, acc_t *out) { *out = a + b + c; }

#if PROBE_V == 8
static void fill(const elem_t in[NA], elem_t A[NA]) {
F:
  for (int i = 0; i < NA; i++) {
#pragma HLS pipeline II=1
    A[i] = in[i];
  }
}
#endif

#if PROBE_V == 7 || PROBE_V == 15
void probe(const elem_t A[NA], acc_t *out) {
#pragma HLS interface mode=ap_memory port=A
#pragma HLS bind_storage variable=A type=ram_t2p impl=bram
#if PROBE_V == 15
// The documented escape hatch: tell dataflow the array does not change, so
// several processes may read it.  Round 1 showed HLS refusing v7 outright
// with [HLS 200-779]; this gives it the fair chance before we conclude.
#pragma HLS stable variable=A
#endif
#pragma HLS dataflow
  acc_t s0, s1, s2;
  rd0(A, &s0);
  rd1(A, &s1);
  rd2(A, &s2);
  comb(s0, s1, s2, out);
}
#else
void probe(const elem_t in[NA], acc_t *out) {
#pragma HLS dataflow
  elem_t A[NA];
#pragma HLS bind_storage variable=A type=ram_t2p impl=bram
  acc_t s0, s1, s2;
  fill(in, A);
  rd0(A, &s0);
  rd1(A, &s1);
  rd2(A, &s2);
  comb(s0, s1, s2, out);
}
#endif

#endif  // group B

// ---------------------------------------------------------------------------
// Group C -- variants 9,10,11: claim 2, the transposed read and row pitch.
//
// B is a 64 x 64 matrix flattened at row pitch PITCH, cyclically partitioned
// into 4 banks.  Four rows of one column are read per cycle.
//
//   PITCH = 64 : offsets 0,64,128,192 -> all congruent mod 4 -> one bank
//   PITCH = 65 : offsets 0,65,130,195 -> residues 0,1,2,3    -> four banks
//
// v11 is the control: identical array, identical pragma, but the row-major
// direction, where the four accesses are trivially in four banks.  It exists
// so a null result in v9/v10 cannot be blamed on the pragma being inert.
// ---------------------------------------------------------------------------
#if PROBE_V >= 9 && PROBE_V <= 11

#define ROWS 64
#define COLS 64
#if PROBE_V == 10
#define PITCH 65
#else
#define PITCH 64
#endif
#define NB (ROWS * PITCH)

void probe(const elem_t in[NB], acc_t *out) {
  elem_t B[NB];
#pragma HLS bind_storage variable=B type=ram_t2p impl=bram
#pragma HLS array_partition variable=B type=cyclic factor=4
FILL:
  for (int i = 0; i < NB; i++) {
#pragma HLS pipeline II=1
    B[i] = in[i];
  }

  acc_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;

#if PROBE_V == 11
OUTER:
  for (int i = 0; i < ROWS; i++) {
  INNER:
    for (int j = 0; j < COLS; j += 4) {
#pragma HLS pipeline II=1
      s0 += (acc_t)B[i * PITCH + j + 0];
      s1 += (acc_t)B[i * PITCH + j + 1];
      s2 += (acc_t)B[i * PITCH + j + 2];
      s3 += (acc_t)B[i * PITCH + j + 3];
    }
  }
#else
OUTER:
  for (int j = 0; j < COLS; j++) {
  INNER:
    for (int i = 0; i < ROWS; i += 4) {
#pragma HLS pipeline II=1
      s0 += (acc_t)B[(i + 0) * PITCH + j];
      s1 += (acc_t)B[(i + 1) * PITCH + j];
      s2 += (acc_t)B[(i + 2) * PITCH + j];
      s3 += (acc_t)B[(i + 3) * PITCH + j];
    }
  }
#endif

  *out = s0 + s1 + s2 + s3;
}

#endif  // group C

// ---------------------------------------------------------------------------
// Group D -- variants 12,13,14: ROUND 2.  Two traversal orders, one array.
//
// Round 1's core probe (v3) read A[i], A[i+1024], A[i+2048]: three disjoint
// contiguous thirds.  HLS split the array into three banks unprompted and hit
// II=1.  That was the easiest case that could still be called a conflict, and
// HLS deserved the win -- but it is not BarrierFlow's case.
//
// In linear attention, kv reads Kp transposed and ksum reads Kp row-wise.
// The two streams cover the SAME elements in DIFFERENT orders.  No single
// cyclic or block factor separates a stride-1 pair and a stride-PITCH pair at
// the same time, so there is no per-array partition for HLS to find.  That is
// the situation G_P is built to model, and this is its minimum reproduction.
//
//   v12  pitch 64, no partition pragma  -- can HLS auto-bank the mixed case,
//                                          the way it auto-banked v3?
//   v13  pitch 64, cyclic factor=4      -- can the user's best pragma do it?
//   v14  pitch 65, cyclic factor=4      -- does padding rescue the mixed case?
// ---------------------------------------------------------------------------
#if PROBE_V >= 12 && PROBE_V <= 14

#define ROWS 64
#define COLS 64
#if PROBE_V == 14
#define PITCH 65
#else
#define PITCH 64
#endif
#define NB (ROWS * PITCH)

void probe(const elem_t in[NB], acc_t *out) {
  elem_t B[NB];
#pragma HLS bind_storage variable=B type=ram_t2p impl=bram
#if PROBE_V == 13 || PROBE_V == 14
#pragma HLS array_partition variable=B type=cyclic factor=4
#endif
FILL:
  for (int i = 0; i < NB; i++) {
#pragma HLS pipeline II=1
    B[i] = in[i];
  }

  acc_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
OUTER:
  for (int j = 0; j < COLS; j++) {
  INNER:
    for (int i = 0; i < ROWS; i += 2) {
#pragma HLS pipeline II=1
      // transposed stream -- the kv read of Kp
      s0 += (acc_t)B[(i + 0) * PITCH + j];
      s1 += (acc_t)B[(i + 1) * PITCH + j];
      // row-major stream -- the ksum reduction over the same Kp
      s2 += (acc_t)B[j * PITCH + i + 0];
      s3 += (acc_t)B[j * PITCH + i + 1];
    }
  }
  *out = s0 + s1 + s2 + s3;
}

#endif  // group D
