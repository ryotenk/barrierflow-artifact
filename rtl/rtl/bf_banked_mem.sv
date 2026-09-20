`timescale 1ns/1ps
// ---------------------------------------------------------------------------
// A banked memory pool: BANKS true-dual-port BRAMs plus the pi_t / h_t decode
// and the request -> bank routing network.
//
// This module is where the compiler's central guarantee meets hardware.  The
// planner proves, cycle by cycle, that no bank ever receives more requests than
// it has ports.  Here that shows up as a fixed 2-requests-per-bank routing
// network with no arbitration and no stalling -- because if the guarantee holds
// there is nothing to arbitrate.  `bank_overflow` reports the case where it
// does not, and the port monitor turns that into a simulation failure.  §24.3:
// "The guarantee is a theorem about a model; the assertion is a check on
// reality."
//
// Requests are presented as NREQ parallel slots.  Slot i carries a *physical
// pool word address* -- aliasing has already been folded in by the address
// generator as a base constant, exactly as §24.5 describes, so this module
// never needs to know which logical tensor a request belongs to.
// ---------------------------------------------------------------------------
module bf_banked_mem
  import bf_pkg::*;
#(
    parameter int WIDTH   = 32,
    parameter int DEPTH   = 1024,   // total pool words (across all banks)
    parameter int BANKS   = 1,      // power of two
    parameter int NREQ    = 4,      // concurrent request slots
    parameter int BANK_FN = 0,      // bf_pkg::BF_CYCLIC_MOD | BF_XOR_FOLD
    parameter int ROUTING = 0,      // bf_pkg::BF_ROUTE_{CROSSBAR,ROTATE,STRIDE}
    parameter int RUNS    = 1,      // rotate/stride: independent runs (1 or 2)
    // Compile-time address stride of each run.  Only its residue mod BANKS
    // matters -- that residue is the whole of what the permutation depends on
    // -- so the compiler may pass either the raw word stride or the residue.
    // Read only in BF_ROUTE_STRIDE mode; BF_ROUTE_ROTATE is the stride-1 case
    // and leaves these at their defaults.
    parameter int STRIDE0 = 1,
    parameter int STRIDE1 = 1,
    // Register the decoded request at the bank inputs, costing one extra cycle
    // of read latency. Round v5 measured the un-pipelined pool at 75.9 MHz with
    // a path that is 86.6% routing across 10 logic levels: the logic is as
    // shallow as it is going to get, and what is left is the physical spread of
    // 16 banks. A register at the bank puts that spread in a cycle of its own.
    // The planner carries the cost as MemoryPlan.read_latency.
    parameter int PIPELINE_REQ = 0,
    // ---- derived; do not override ----
    // Each run's stride reduced mod BANKS, and its multiplicative inverse.
    // The inverse is what builds the fixed permutation: bank b is fed by slot
    // (b - base) * d^-1 mod B.  Both are elaboration-time constants, so the
    // permutation is wiring and the only logic left is the barrel rotation.
    localparam int RUN_D0 = (BANKS <= 1) ? 1 : (STRIDE0 % BANKS),
    localparam int RUN_D1 = (BANKS <= 1) ? 1
                          : (((RUNS > 1) ? STRIDE1 : STRIDE0) % BANKS),
    localparam int RUN_I0 = (BANKS <= 1) ? 0 : bf_pkg::bf_mod_inv(RUN_D0, BANKS),
    localparam int RUN_I1 = (BANKS <= 1) ? 0 : bf_pkg::bf_mod_inv(RUN_D1, BANKS),
    localparam int PA_W       = bf_pkg::bf_aw(DEPTH),
    localparam int BANK_DEPTH = (DEPTH + BANKS - 1) / BANKS,
    localparam int LA_W       = bf_pkg::bf_aw(BANK_DEPTH),
    localparam int BSEL_W     = bf_pkg::bf_aw(BANKS),
    localparam int CNT_W      = $clog2(NREQ + 1)
) (
    input  logic                     clk,
    input  logic                     rst_n,

    input  logic [NREQ-1:0]          req_valid,
    input  logic [NREQ-1:0]          req_we,
    input  logic [PA_W-1:0]          req_addr [NREQ],
    input  logic [WIDTH-1:0]         req_wdata[NREQ],
    output logic [WIDTH-1:0]         req_rdata[NREQ],
    output logic [NREQ-1:0]          req_rvalid,

    output logic                     bank_overflow,
    // Structured-routing modes only: the compiler promised every access was a
    // run at the declared stride, and this cycle's addresses were not.
    // Reported, never silently mis-served -- the same "trust but assert" rule
    // as bank_overflow.
    output logic                     pattern_violation
);

  // A stride sharing a factor with the bank count collapses the run onto
  // BANKS/gcd distinct banks; no permutation network can separate that, so it
  // is a compiler bug rather than a runtime condition.  Caught at elaboration.
  initial begin
    if (ROUTING == bf_pkg::BF_ROUTE_STRIDE && BANKS > 1) begin
      if (((RUN_D0 * RUN_I0) % BANKS) != 1)
        $fatal(1, "bf_banked_mem: STRIDE0=%0d not invertible mod BANKS=%0d",
               STRIDE0, BANKS);
      if (RUNS > 1 && ((RUN_D1 * RUN_I1) % BANKS) != 1)
        $fatal(1, "bf_banked_mem: STRIDE1=%0d not invertible mod BANKS=%0d",
               STRIDE1, BANKS);
    end
  end

  // ---- decode: every slot resolves to (bank, local address) ---------------
  logic [BSEL_W-1:0] slot_bank  [NREQ];
  logic [LA_W-1:0]   slot_local [NREQ];

  always_comb begin
    for (int i = 0; i < NREQ; i++) begin
      slot_bank[i]  = BSEL_W'(bf_bank_index(int'(req_addr[i]), BANKS, BANK_FN));
      slot_local[i] = LA_W'(bf_local_addr(int'(req_addr[i]), BANKS));
    end
  end

  // ---- routing: for each bank take the first two slots targeting it -------
  // Fixed priority, no arbiter.  A third hit is an overflow, not a stall.
  logic                  bp_en   [BANKS][2];
  logic                  bp_we   [BANKS][2];
  logic [LA_W-1:0]       bp_addr [BANKS][2];
  logic [WIDTH-1:0]      bp_din  [BANKS][2];
  logic [WIDTH-1:0]      bq_dout [BANKS][2];

  // which slot each bank port is serving this cycle (for read return)
  logic [BSEL_W-1:0]     slot_bank_q [NREQ];
  logic [NREQ-1:0]       slot_port_q;
  logic [NREQ-1:0]       slot_valid_q;
  logic                  overflow_c;
  logic                  pattern_bad_c;

  // ---- ROTATE / STRIDE: the network the affine case actually needs -------
  // When a run reads at a compile-time stride d, slot k lands in bank
  // (S + k*d) mod B for a single runtime S, so routing is two B-element barrel
  // rotations preceded by a fixed permutation, rather than a bank-by-bank
  // selection over all NREQ slots.  d = 1 is the unit-stride ROTATE case and
  // its permutation is the identity, so the two modes share this entire path.
  localparam int FWD_W = LA_W + WIDTH + 2;   // local addr + data + we + en
  // One rotation amount per run.  RUNS=1 is a single unit-stride run spread
  // over both ports; RUNS=2 is two independent runs, one per port -- which is
  // what a pool read concurrently by two operations actually sees, and the
  // case that previously fell back to the full crossbar.
  // Driven and read only under the structured-routing modes; the crossbar
  // branch of the generate leaves them tied off, which lint reads as unused.
  /* verilator lint_off UNUSEDSIGNAL */
  logic [BSEL_W-1:0] rot_s [2], rot_neg_s [2], rot_s_q [2];
  logic [FWD_W-1:0]  fwd_in  [2][BANKS];
  logic [FWD_W-1:0]  fwd_out [2][BANKS];
  logic [WIDTH-1:0]  ret_in  [2][BANKS];
  logic [WIDTH-1:0]  ret_out [2][BANKS];
  /* verilator lint_on UNUSEDSIGNAL */

  // Run g starts at slot g*BANKS; with RUNS=1 both ports share run 0's amount.
  always_comb begin
    for (int g = 0; g < 2; g++) begin
      automatic logic [$clog2(NREQ > 1 ? NREQ : 2)-1:0] src =
          (RUNS > 1 && g == 1 && BANKS < NREQ) ? BANKS[$clog2(NREQ > 1 ? NREQ : 2)-1:0] : '0;
      rot_s[g]     = slot_bank[src];
      rot_neg_s[g] = BSEL_W'((BANKS - int'(rot_s[g])) % BANKS);
    end
  end

  generate
    if (ROUTING != bf_pkg::BF_ROUTE_CROSSBAR) begin : g_rotate_net
      // Pack slot p*BANKS + k into position (k * d) mod B of port p's input
      // vector, so that after rotating by -base the vector is already in bank
      // order.  d = 1 (ROTATE) makes this the identity packing.  Written as
      // "position j carries slot j*d^-1" so every position is driven exactly
      // once -- the two forms are the same permutation, but this one is
      // obviously total.
      always_comb begin
        for (int p = 0; p < 2; p++) begin
          for (int j = 0; j < BANKS; j++) begin
            automatic int k   = (BANKS <= 1) ? 0
                              : ((j * ((p == 0) ? RUN_I0 : RUN_I1)) % BANKS);
            automatic int idx = p * BANKS + k;
            if (idx < NREQ)
              fwd_in[p][j] = {req_valid[idx], req_we[idx],
                              slot_local[idx], req_wdata[idx]};
            else
              fwd_in[p][j] = '0;
          end
        end
      end

      for (genvar p = 0; p < 2; p++) begin : g_fwd
        bf_barrel_rotate #(.N(BANKS), .W(FWD_W)) u_fwd (
          .din(fwd_in[p]), .amt(rot_neg_s[p]), .dout(fwd_out[p]));
        bf_barrel_rotate #(.N(BANKS), .W(WIDTH)) u_ret (
          .din(ret_in[p]), .amt(rot_s_q[p]), .dout(ret_out[p]));
      end
    end else begin : g_no_rotate_net
      for (genvar p = 0; p < 2; p++) begin : g_tie
        for (genvar k = 0; k < BANKS; k++) begin : g_tie_k
          assign fwd_out[p][k] = '0;
          assign ret_out[p][k] = '0;
        end
      end
      always_comb begin
        for (int p = 0; p < 2; p++)
          for (int k = 0; k < BANKS; k++)
            fwd_in[p][k] = '0;
      end
    end
  endgenerate

  // Crossbar rank: how many earlier valid slots want the same bank as slot i.
  // Slot i takes port `xb_rank[i]`, and a rank of 2 or more is an overflow --
  // the compiler's per-bank port guarantee has been broken. Computed as a
  // prefix count so every slot's rank is independent; the fixed-priority sweep
  // this replaces was a NREQ-deep serial chain and, together with the same
  // pattern in bf_pool, the critical path of every configuration in synthesis
  // round v4 (-71 ns at NREQ=32).
  //
  // Only the crossbar needs it.  Under structured routing a slot's position in
  // its run window already fixes its bank and port, so the count answers a
  // question nobody asks; the generate keeps it out of the netlist rather than
  // trusting constant-folding to notice, which is the same reason slot_port_c
  // below is guarded.
  /* verilator lint_off UNUSEDSIGNAL */
  logic [CNT_W-1:0] xb_rank [NREQ];
  /* verilator lint_on UNUSEDSIGNAL */
  // Slot refused because its bank already has both ports taken.  This is the
  // one place that decision is made: bf_pool used to make it too, ahead of the
  // routing network, which put a 32-wide popcount between the request address
  // and the bank enable of every pool in the design -- the measured critical
  // path of round v6.  Deciding it here costs nothing extra, because the rank
  // it needs is the rank the crossbar was already computing.
  logic [NREQ-1:0] xb_drop;
  generate
    if (ROUTING == bf_pkg::BF_ROUTE_CROSSBAR) begin : g_xb_rank
      always_comb begin
        for (int i = 0; i < NREQ; i++) begin
          // As in bf_pool: set independent bits, then one $countones, so the
          // tool builds a popcount tree rather than a chain of adders.
          automatic logic [NREQ-1:0] earlier_same = '0;
          for (int j = 0; j < NREQ; j++)
            if (j < i && req_valid[j] && slot_bank[j] == slot_bank[i])
              earlier_same[j] = 1'b1;
          xb_rank[i] = CNT_W'($countones(earlier_same));
          xb_drop[i] = req_valid[i] && (int'(xb_rank[i]) >= 2);
        end
      end
    end else begin : g_no_xb_rank
      // Structured routing packs each run into a bank-order vector by a
      // bijection, so two slots of a run can never collide and the two runs
      // drive different bank ports.  Over-subscription is not possible to
      // begin with; a mis-analysed stride is caught by pattern_bad_c instead.
      always_comb begin
        for (int i = 0; i < NREQ; i++) xb_rank[i] = '0;
      end
      assign xb_drop = '0;
    end
  endgenerate

  always_comb begin
    overflow_c = 1'b0;
    pattern_bad_c = 1'b0;
    for (int b = 0; b < BANKS; b++) begin
      for (int p = 0; p < 2; p++) begin
        bp_en[b][p]   = 1'b0;
        bp_we[b][p]   = 1'b0;
        bp_addr[b][p] = '0;
        bp_din[b][p]  = '0;
      end
    end
    if (ROUTING != bf_pkg::BF_ROUTE_CROSSBAR) begin
      // Bank b, port p is fed by the rotated vector directly -- no search.
      for (int p = 0; p < 2; p++) begin
        for (int b = 0; b < BANKS; b++) begin
          bp_en[b][p]   = fwd_out[p][b][FWD_W-1];
          bp_we[b][p]   = fwd_out[p][b][FWD_W-2];
          bp_addr[b][p] = fwd_out[p][b][WIDTH +: LA_W];
          bp_din[b][p]  = fwd_out[p][b][WIDTH-1:0];
        end
      end
      // The compiler promised slot i of run g lands in bank (S_g + k*d_g) mod
      // B, where g = i / BANKS and k = i % BANKS. Check it rather than trust
      // it -- this is the §24.3 rule, and it is the only thing standing
      // between a mis-analysed stride and silently wrong data.
      for (int i = 0; i < NREQ; i++) begin
        if (req_valid[i]) begin
          automatic logic g = (i >= BANKS);
          automatic int   k = i % BANKS;
          automatic int   d = (i < BANKS) ? RUN_D0 : RUN_D1;
          if (i >= 2 * BANKS) pattern_bad_c = 1'b1;
          else if (slot_bank[i] != BSEL_W'((int'(rot_s[g]) + k * d) % BANKS))
            pattern_bad_c = 1'b1;
        end
      end
    end else begin
      // Bank b, port p is driven by the one slot whose bank is b and whose rank
      // is p. Ranks are distinct by construction, so no arbitration is needed
      // and the assignments are independent of one another.
      for (int i = 0; i < NREQ; i++) begin
        automatic logic [BSEL_W-1:0] b = slot_bank[i];
        if (req_valid[i]) begin
          if (int'(xb_rank[i]) < 2) begin
            bp_en[b][xb_rank[i][0]]   = 1'b1;
            bp_we[b][xb_rank[i][0]]   = req_we[i];
            bp_addr[b][xb_rank[i][0]] = slot_local[i];
            bp_din[b][xb_rank[i][0]]  = req_wdata[i];
          end else begin
            // More than ports_per_bank requests to one bank in one cycle: the
            // compiler's legality proof has been violated.
            overflow_c = 1'b1;
          end
        end
      end
    end
  end

  // Bank read data feeds the return rotation.
  always_comb begin
    for (int p = 0; p < 2; p++)
      for (int b = 0; b < BANKS; b++)
        ret_in[p][b] = bq_dout[b][p];
  end

  // Which port a slot was routed to, recomputed identically for read return.
  //
  // Only the crossbar needs this: under structured routing the slot's position
  // in its run window already fixes the port, so the whole computation is dead
  // there and the generate keeps it out of the netlist. That matters because it
  // used to be built regardless, and it is the same serial sweep that made the
  // replica dealing in bf_pool the critical path -- see the note there.
  //
  // A slot goes to port 1 exactly when one earlier valid slot wants the same
  // bank, so the port is a prefix count capped at one: independent per slot,
  // O(log NREQ) deep instead of a NREQ-long chain of indexed updates.
  logic [NREQ-1:0] slot_port_c;
  generate
    if (ROUTING == bf_pkg::BF_ROUTE_CROSSBAR) begin : g_port_sel
      always_comb begin
        for (int i = 0; i < NREQ; i++)
          slot_port_c[i] = req_valid[i] && (xb_rank[i] == 1);
      end
    end else begin : g_no_port_sel
      assign slot_port_c = '0;
    end
  endgenerate

  // ---- optional register at the bank inputs -------------------------------
  // With PIPELINE_REQ the long haul from the routing network out to physically
  // scattered block RAMs gets a cycle to itself, and the decode gets the rest.
  logic             bq_en   [BANKS][2];
  logic             bq_we   [BANKS][2];
  logic [LA_W-1:0]  bq_addr [BANKS][2];
  logic [WIDTH-1:0] bq_din  [BANKS][2];

  generate
    if (PIPELINE_REQ) begin : g_req_pipe
      always_ff @(posedge clk) begin
        if (!rst_n) begin
          for (int b = 0; b < BANKS; b++)
            for (int p = 0; p < 2; p++) begin
              bq_en[b][p] <= 1'b0;
              bq_we[b][p] <= 1'b0;
            end
        end else begin
          for (int b = 0; b < BANKS; b++)
            for (int p = 0; p < 2; p++) begin
              bq_en[b][p]   <= bp_en[b][p];
              bq_we[b][p]   <= bp_we[b][p];
              bq_addr[b][p] <= bp_addr[b][p];
              bq_din[b][p]  <= bp_din[b][p];
            end
        end
      end
    end else begin : g_req_direct
      always_comb begin
        for (int b = 0; b < BANKS; b++)
          for (int p = 0; p < 2; p++) begin
            bq_en[b][p]   = bp_en[b][p];
            bq_we[b][p]   = bp_we[b][p];
            bq_addr[b][p] = bp_addr[b][p];
            bq_din[b][p]  = bp_din[b][p];
          end
      end
    end
  endgenerate

  // ---- the banks ----------------------------------------------------------
  genvar gb;
  generate
    for (gb = 0; gb < BANKS; gb++) begin : g_bank
      bf_tdp_bram #(.WIDTH(WIDTH), .DEPTH(BANK_DEPTH)) u_bank (
        .clk    (clk),
        .en_a   (bq_en[gb][0]), .we_a(bq_we[gb][0]),
        .addr_a (bq_addr[gb][0]), .din_a(bq_din[gb][0]), .dout_a(bq_dout[gb][0]),
        .en_b   (bq_en[gb][1]), .we_b(bq_we[gb][1]),
        .addr_b (bq_addr[gb][1]), .din_b(bq_din[gb][1]), .dout_b(bq_dout[gb][1])
      );
    end
  endgenerate

  // ---- read return -------------------------------------------------------
  // Everything the return path needs must arrive with the data, so each of
  // these is delayed by the BRAM's own cycle plus the optional input register.
  localparam int RET_STAGES = 1 + PIPELINE_REQ;

  logic [BSEL_W-1:0] rot_s_d      [RET_STAGES][2];
  logic [BSEL_W-1:0] slot_bank_d  [RET_STAGES][NREQ];
  logic [NREQ-1:0]   slot_valid_d [RET_STAGES];
  logic [NREQ-1:0]   slot_port_d  [RET_STAGES];

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int s = 0; s < RET_STAGES; s++) begin
        slot_valid_d[s] <= '0;
        slot_port_d[s]  <= '0;
        rot_s_d[s][0]   <= '0;
        rot_s_d[s][1]   <= '0;
      end
      bank_overflow     <= 1'b0;
      pattern_violation <= 1'b0;
    end else begin
      rot_s_d[0][0]   <= rot_s[0];
      rot_s_d[0][1]   <= rot_s[1];
      slot_port_d[0]  <= slot_port_c;
      for (int i = 0; i < NREQ; i++) begin
        slot_bank_d[0][i]  <= slot_bank[i];
        // A refused slot returns no data, so it must not return rvalid
        // either.  bf_pool relied on this being suppressed upstream of the
        // routing network; it is suppressed here now, one rank instead of two.
        slot_valid_d[0][i] <= req_valid[i] & ~req_we[i] & ~xb_drop[i];
      end
      for (int s = 1; s < RET_STAGES; s++) begin
        rot_s_d[s][0]   <= rot_s_d[s-1][0];
        rot_s_d[s][1]   <= rot_s_d[s-1][1];
        slot_port_d[s]  <= slot_port_d[s-1];
        slot_valid_d[s] <= slot_valid_d[s-1];
        for (int i = 0; i < NREQ; i++)
          slot_bank_d[s][i] <= slot_bank_d[s-1][i];
      end
      // Telemetry stays aligned to the cycle the request was issued, not to
      // the data return: a violation is reported when it happens.
      pattern_violation <= pattern_bad_c;
      bank_overflow     <= overflow_c;
    end
  end

  always_comb begin
    rot_s_q[0]   = rot_s_d[RET_STAGES-1][0];
    rot_s_q[1]   = rot_s_d[RET_STAGES-1][1];
    slot_port_q  = slot_port_d[RET_STAGES-1];
    slot_valid_q = slot_valid_d[RET_STAGES-1];
    for (int i = 0; i < NREQ; i++) slot_bank_q[i] = slot_bank_d[RET_STAGES-1][i];
  end

  always_comb begin
    for (int i = 0; i < NREQ; i++) begin
      if (ROUTING != bf_pkg::BF_ROUTE_CROSSBAR) begin
        // Slot p*BANKS + k reads position (k*d) mod B of port p's rotated
        // return vector -- the same fixed permutation, applied on the way out.
        req_rdata[i] = ret_out[i / BANKS]
                              [(BANKS <= 1) ? 0
                               : (((i % BANKS) * ((i < BANKS) ? RUN_D0 : RUN_D1))
                                  % BANKS)];
      end else begin
        req_rdata[i] = bq_dout[slot_bank_q[i]][slot_port_q[i]];
      end
    end
    req_rvalid = slot_valid_q;
  end

endmodule
