`timescale 1ns/1ps
// ---------------------------------------------------------------------------
// Runtime barrel rotation of an N-element vector, in log2(N) stages.
//
//     dout[i] = din[(i + amt) mod N]
//
// This is the network that replaces the general crossbar when the compiler can
// prove the access pattern is a rotation.  The cost difference is the whole
// point: a general n-to-1 selection per bank costs O(N) muxes per element,
// while this costs O(log N) -- for 16 banks, four stages of 2:1 muxes instead
// of a 16:1 mux tree.
//
// Calibration measured the crossbar at 21,552 LUTs for a 16-bank pool serving
// 16 requests; see docs/EXPERIMENTS.md, sec. 6.
// ---------------------------------------------------------------------------
module bf_barrel_rotate #(
    parameter int N = 16,   // element count, power of two
    parameter int W = 32,   // bits per element
    // ---- derived; do not override ----
    localparam int SEL_W = (N <= 1) ? 1 : $clog2(N),
    localparam int STAGES = (N <= 1) ? 0 : $clog2(N)
) (
    input  logic [W-1:0]     din  [N],
    // A one-element vector has nothing to rotate, so amt goes unread there.
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [SEL_W-1:0] amt,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [W-1:0]     dout [N]
);

  generate
    if (N <= 1) begin : g_trivial
      assign dout[0] = din[0];
    end else begin : g_rotate
      // stage[s] holds the vector rotated by the low s bits of `amt`.
      // Lint tools flag this as circular because the whole 2-D array is one
      // node to them; stage[s+1] reads only stage[s], so it is acyclic by
      // construction.
      /* verilator lint_off UNOPTFLAT */
      logic [W-1:0] stage [STAGES+1][N];
      /* verilator lint_on UNOPTFLAT */

      for (genvar i = 0; i < N; i++) begin : g_in
        assign stage[0][i] = din[i];
      end

      for (genvar s = 0; s < STAGES; s++) begin : g_stage
        for (genvar i = 0; i < N; i++) begin : g_elem
          localparam int SHIFTED = (i + (1 << s)) % N;
          assign stage[s+1][i] = amt[s] ? stage[s][SHIFTED] : stage[s][i];
        end
      end

      for (genvar i = 0; i < N; i++) begin : g_out
        assign dout[i] = stage[STAGES][i];
      end
    end
  endgenerate

endmodule
