`timescale 1ns/1ps
// ---------------------------------------------------------------------------
// One physical memory pool -- the RTL image of a single MemoryPlan.
//
// Parameters correspond one-for-one to the fields the planner chose:
//
//     MemoryPlan.physical_depth      -> DEPTH
//     MemoryPlan.word_width          -> WIDTH
//     MemoryPlan.banks               -> BANKS
//     MemoryPlan.replicas            -> REPLICAS
//     MemoryPlan.bank_function       -> BANK_FN
//     MemoryPlan.replication_policy  -> POLICY
//
// so that a reader of the emitted RTL can reconstruct the memory half of Theta
// without consulting the compiler, which is the auditability §24.3 asks for.
//
// Replication semantics follow §13.1 / eq 66:
//   READ_ONLY  -- mirrors accept no writes; there is no coherence mechanism.
//   BROADCAST  -- every write lands in every replica in the same cycle, so a
//                 write costs one port in each, while a read is answered by
//                 whichever replica is free.  That is exactly the admission
//                 rule the checker enforces:
//                     reads + REPLICAS*writes <= REPLICAS*ports_per_bank
// ---------------------------------------------------------------------------
module bf_pool
  import bf_pkg::*;
#(
    parameter int WIDTH    = 32,
    parameter int DEPTH    = 1024,
    parameter int BANKS    = 1,
    parameter int REPLICAS = 1,
    parameter int BANK_FN  = 0,   // bf_pkg::BF_CYCLIC_MOD | BF_XOR_FOLD
    parameter int POLICY   = 0,   // bf_pkg::BF_REP_NONE | READ_ONLY | BROADCAST
    parameter int ROUTING  = 0,   // bf_pkg::BF_ROUTE_{CROSSBAR,ROTATE,STRIDE}
    parameter int RUNS     = 1,   // rotate/stride: independent runs per replica
    parameter int STRIDE0  = 1,   // stride mode: each run's compile-time stride
    parameter int STRIDE1  = 1,
    parameter int PIPELINE_REQ = 0,  // register at the bank inputs: +1 read cycle
    // Deal reads to replicas by *source* rather than by bank-hit order.  A
    // replicated pool's requests are grouped in slot order -- slots
    // [r*2*BANKS, (r+1)*2*BANKS) belong to replica r, and within that the two
    // halves are its two run windows -- so the assignment is fixed at
    // elaboration and each replica sees one or two whole lane vectors instead
    // of an interleaving of everyone's.  A lane vector is a progression, so
    // the replica can be routed by rotation; dealing by bank-hit rank cannot
    // be, which is why a pool read by more sources than there are run windows
    // used to fall back to the crossbar however many mirrors it had.
    //
    // Requires NREQ <= REPLICAS * 2 * BANKS, checked below.
    parameter int DEAL_STATIC = 0,
    parameter int NREQ     = 4,
    // ---- derived; do not override ----
    localparam int PA_W   = bf_pkg::bf_aw(DEPTH),
    localparam int BSEL_W = bf_pkg::bf_aw(BANKS),
    localparam int RSEL_W = bf_pkg::bf_aw(REPLICAS),
    // Slots per replica.  Under static dealing a replica only ever sees its
    // own window pair, so its memory is built that wide rather than NREQ wide
    // -- which is most of the saving, since the router scales with its request
    // count.
    localparam int MEM_NREQ = DEAL_STATIC ? (2 * BANKS) : NREQ
) (
    input  logic             clk,
    input  logic             rst_n,

    // Pre-kernel fill.  FINAL_RESULTS.md states the modelling assumption that
    // a read-only mirror "is assumed populated before timed kernel execution";
    // this is that path.  While high, writes are accepted and broadcast to
    // every replica regardless of POLICY, so a DMA can load all mirrors.  It
    // must be low for the whole of the timed region.
    input  logic             init_mode,

    input  logic [NREQ-1:0]  req_valid,
    input  logic [NREQ-1:0]  req_we,
    input  logic [PA_W-1:0]  req_addr [NREQ],
    input  logic [WIDTH-1:0] req_wdata[NREQ],
    output logic [WIDTH-1:0] req_rdata[NREQ],
    output logic [NREQ-1:0]  req_rvalid,

    // Legality telemetry. Asserted for one cycle when the hardware sees demand
    // the compiler promised would not occur.
    output logic             bank_overflow,
    output logic             illegal_write,
    // Structured routing saw a set of addresses that was not the constant-
    // stride run the compiler promised.
    output logic             pattern_violation
);

  // ---- deal reads across replicas ----------------------------------------
  // The k-th read to a given bank goes to replica k/2, which keeps every
  // replica within its two ports per bank.  Writes under BROADCAST go
  // everywhere; under READ_ONLY they go nowhere and raise illegal_write.
  //
  // `k` is a *rank*: how many earlier slots already asked for this bank.  The
  // obvious way to compute it is a running counter swept across the slots, and
  // that is what this module did until synthesis round v4 measured it. A sweep
  // is a serial dependency NREQ deep with a BANKS-wide indexed update at every
  // step, and it was the critical path of every configuration: 95 logic levels
  // and -71 ns of slack at NREQ=32, or 12 MHz against a 100 MHz target. Timing
  // scaled with NREQ and barely with BANKS, which is the signature of the
  // sweep rather than of the routing network.
  //
  // The rank is a prefix count, so it is computed as one: `hot[i][b]` marks
  // slot i as a reader of bank b, and the rank of slot i is the popcount of
  // the earlier entries in its bank's column. Every rank is then independent,
  // giving O(log NREQ) depth instead of O(NREQ) -- 5 levels at NREQ=32 rather
  // than 32 -- for the same answer, which is what the benches check.
  localparam int CNT_W = $clog2(NREQ + 1);

  logic [RSEL_W-1:0] slot_rep [NREQ];
  logic [NREQ-1:0]   slot_over;
  logic              illegal_c;

  /* verilator lint_off UNUSEDSIGNAL */
  logic [BANKS-1:0]  slot_hot  [NREQ];   // which bank each read slot wants
  logic [CNT_W-1:0]  slot_rank [NREQ];   // earlier reads already in that bank
  /* verilator lint_on UNUSEDSIGNAL */

  // The rank exists to deal reads across replicas, and that is the only thing
  // that needs it.  A pool with a single replica has no dealing to do, so it
  // skips the count entirely.
  //
  // It used to be computed regardless, because it also refused a slot whose
  // bank was already fully subscribed.  That refusal now lives in
  // bf_banked_mem, which under the crossbar is ranking the same slots anyway
  // and under structured routing cannot over-subscribe a bank at all.  Keeping
  // a second copy here cost 32 pairwise bank compares feeding a popcount tree
  // -- seven logic levels sitting between the request address and the bank
  // enable, which round v6 measured as the critical path of the whole design.
  // Static dealing needs no rank at all: the replica is a slot's own index.
  localparam bit DEALS = (REPLICAS > 1) && !DEAL_STATIC;

  generate
    if (DEALS) begin : g_deal
      always_comb begin
        for (int i = 0; i < NREQ; i++) begin
          automatic logic [BSEL_W-1:0] b =
              BSEL_W'(bf_bank_index(int'(req_addr[i]), BANKS, BANK_FN));
          slot_hot[i] = '0;
          // Writes take no rank: under BROADCAST they land in every replica,
          // and under READ_ONLY they are refused outright.
          if (req_valid[i] && !req_we[i]) slot_hot[i][b] = 1'b1;
        end
      end

      // Rank as a prefix popcount. Each slot sums the earlier hot bits in its
      // own bank column; the sums are independent of one another, so the tool
      // is free to build them as adder trees.
      always_comb begin
        for (int i = 0; i < NREQ; i++) begin
          // Mark the earlier slots sharing this bank, then count them in one
          // go.  Setting independent bits and calling $countones asks the tool
          // for a balanced popcount tree; accumulating with `n = n + 1` across
          // the loop would hand it a chain of adders and re-create the depth
          // this is meant to remove.
          automatic logic [NREQ-1:0] earlier_same = '0;
          for (int j = 0; j < NREQ; j++)
            if (j < i && (slot_hot[j] & slot_hot[i]) != '0)
              earlier_same[j] = 1'b1;
          slot_rank[i] = CNT_W'($countones(earlier_same));
        end
      end

      always_comb begin
        for (int i = 0; i < NREQ; i++) begin
          slot_rep[i]  = '0;
          slot_over[i] = 1'b0;
          if (req_valid[i] && !req_we[i]) begin
            slot_rep[i] = RSEL_W'(slot_rank[i] >> 1);
            // No replica left to deal this slot to.  Unlike bank
            // over-subscription this is a pool-level fact that bf_banked_mem
            // cannot see, so it is still decided -- and still squelched --
            // here.
            if (int'(slot_rank[i]) >= 2 * REPLICAS) slot_over[i] = 1'b1;
          end
        end
      end
    end else begin : g_no_deal
      always_comb begin
        for (int i = 0; i < NREQ; i++) begin
          slot_hot[i]  = '0;
          slot_rank[i] = '0;
          // Under static dealing this is the slot's own index divided by the
          // window pair size -- constant per slot, so it is wiring, not logic.
          slot_rep[i]  = DEAL_STATIC ? RSEL_W'(i / MEM_NREQ) : '0;
          slot_over[i] = 1'b0;
        end
      end
    end
  endgenerate

  // The slot layout static dealing assumes: every request must fall inside
  // some replica's window pair, or requests would be silently unrouted.
  initial begin
    if (DEAL_STATIC && (NREQ > REPLICAS * 2 * BANKS))
      $fatal(1, "bf_pool: DEAL_STATIC needs NREQ (%0d) <= REPLICAS*2*BANKS (%0d)",
             NREQ, REPLICAS * 2 * BANKS);
    if (DEAL_STATIC && (ROUTING == BF_ROUTE_CROSSBAR))
      $fatal(1, "bf_pool: DEAL_STATIC is for structured routing; ROUTING is crossbar");
  end

  // Declared here rather than beside the fan-out that consumes it, because
  // illegal_c below also reads it and SystemVerilog requires declaration
  // before use. Verilator accepted the other order; xsim's VRFC does not, and
  // it is right to -- IEEE 1800 gives no forward reference for a module-level
  // net. Caught by the xsim sweep, which is the reason that sweep exists.
  logic write_cycle;
  always_comb write_cycle = |(req_valid & req_we);

  always_comb begin
    illegal_c = 1'b0;
    for (int i = 0; i < NREQ; i++) begin
      if (req_valid[i] && req_we[i] && (POLICY == BF_REP_READ_ONLY)
          && (REPLICAS > 1) && !init_mode) illegal_c = 1'b1;
      // Static dealing writes from the low block only, and cannot serve a read
      // in the same cycle -- see the fan-out above.
      if (DEAL_STATIC && req_valid[i] && req_we[i] && (i >= MEM_NREQ))
        illegal_c = 1'b1;
      if (DEAL_STATIC && req_valid[i] && !req_we[i] && write_cycle)
        illegal_c = 1'b1;
    end
  end

  // ---- per-replica request fan-out ---------------------------------------
  // Each replica's memory is MEM_NREQ wide.  Without static dealing that is
  // NREQ and every replica is offered every slot, filtered by rep_valid.  With
  // it, replica r is wired to slots [r*MEM_NREQ, (r+1)*MEM_NREQ) and nothing
  // else -- so `src(r, j)` below is the one place the two conventions differ.
  logic [MEM_NREQ-1:0]  rep_valid [REPLICAS];
  logic [MEM_NREQ-1:0]  rep_we    [REPLICAS];
  logic [PA_W-1:0]      rep_addr  [REPLICAS][MEM_NREQ];
  logic [WIDTH-1:0]     rep_wdata [REPLICAS][MEM_NREQ];
  logic [WIDTH-1:0]     rep_rdata [REPLICAS][MEM_NREQ];
  logic [MEM_NREQ-1:0]  rep_rvalid[REPLICAS];
  logic [REPLICAS-1:0]  rep_overflow;
  logic [REPLICAS-1:0]  rep_pattern_bad;

  // Static dealing splits the slot space between replicas, which is exactly
  // what makes a write awkward: a write has to land in *every* replica, and no
  // single slot is wired to all of them.  So the pool has two modes.
  //
  //   read cycle   -- replica r's local slot j is global slot r*MEM_NREQ + j,
  //                   the wiring the whole scheme exists for.
  //   write cycle  -- every replica takes the low block, slots 0..MEM_NREQ-1,
  //                   so one write reaches all mirrors. This is the fill path
  //                   (init_mode) and the BROADCAST update path.
  //
  // A cycle cannot be both, because a replica's local slot j would have to
  // carry a write and someone else's read at once. Mixing them is reported
  // through illegal_write rather than silently mis-served -- the same
  // "trust but assert" rule as everywhere else. It costs nothing real: a pool
  // wide enough to want static dealing is a read-mostly mirror, filled before
  // the timed region.
  always_comb begin
    for (int r = 0; r < REPLICAS; r++) begin
      for (int j = 0; j < MEM_NREQ; j++) begin
        automatic int i = (DEAL_STATIC && !write_cycle) ? (r * MEM_NREQ + j) : j;
        rep_addr [r][j] = req_addr [i];
        rep_wdata[r][j] = req_wdata[i];
        if (req_valid[i] && req_we[i]) begin
          // Broadcast-on-write: the same write in every replica, same cycle.
          // During init every replica is written too, whatever the policy.
          rep_valid[r][j] = (REPLICAS == 1) || (POLICY == BF_REP_BROADCAST) || init_mode;
          rep_we[r][j]    = rep_valid[r][j];
        end else if (DEAL_STATIC) begin
          // The slot is this replica's by construction; there is nothing to
          // decide and nothing to squelch.
          rep_valid[r][j] = req_valid[i];
          rep_we[r][j]    = 1'b0;
        end else begin
          rep_valid[r][j] = req_valid[i] && (int'(slot_rep[i]) == r) && !slot_over[i];
          rep_we[r][j]    = 1'b0;
        end
      end
    end
  end

  genvar gr;
  generate
    for (gr = 0; gr < REPLICAS; gr++) begin : g_replica
      bf_banked_mem #(
        .WIDTH(WIDTH), .DEPTH(DEPTH), .BANKS(BANKS),
        .NREQ(MEM_NREQ), .BANK_FN(BANK_FN), .ROUTING(ROUTING), .RUNS(RUNS),
        .STRIDE0(STRIDE0), .STRIDE1(STRIDE1), .PIPELINE_REQ(PIPELINE_REQ)
      ) u_mem (
        .clk(clk), .rst_n(rst_n),
        .req_valid (rep_valid[gr]),
        .req_we    (rep_we[gr]),
        .req_addr  (rep_addr[gr]),
        .req_wdata (rep_wdata[gr]),
        .req_rdata (rep_rdata[gr]),
        .req_rvalid(rep_rvalid[gr]),
        .bank_overflow(rep_overflow[gr]),
        .pattern_violation(rep_pattern_bad[gr])
      );
    end
  endgenerate

  // ---- read return: pick the replica the request was dealt to ------------
  // Delayed by however many cycles the pool takes to return data, so the
  // replica a slot was dealt to is still known when its data arrives.
  localparam int RET_STAGES = 1 + PIPELINE_REQ;

  logic [RSEL_W-1:0] slot_rep_d [RET_STAGES][NREQ];
  logic [NREQ-1:0]   slot_over_d[RET_STAGES];
  logic [RSEL_W-1:0] slot_rep_q [NREQ];
  logic [NREQ-1:0]   slot_over_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      for (int s = 0; s < RET_STAGES; s++) slot_over_d[s] <= '0;
      illegal_write <= 1'b0;
    end else begin
      for (int i = 0; i < NREQ; i++) slot_rep_d[0][i] <= slot_rep[i];
      slot_over_d[0] <= slot_over;
      for (int s = 1; s < RET_STAGES; s++) begin
        slot_over_d[s] <= slot_over_d[s-1];
        for (int i = 0; i < NREQ; i++) slot_rep_d[s][i] <= slot_rep_d[s-1][i];
      end
      illegal_write <= illegal_c;
    end
  end

  always_comb begin
    slot_over_q = slot_over_d[RET_STAGES-1];
    for (int i = 0; i < NREQ; i++) slot_rep_q[i] = slot_rep_d[RET_STAGES-1][i];
  end

  // The replicas register their own telemetry; registering it again here would
  // report a violation one cycle later than it happened.  Only the pool-level
  // dealing overflow needs aligning, and that is what slot_over_q is for.
  assign bank_overflow     = (|rep_overflow) | (|slot_over_q);
  assign pattern_violation = |rep_pattern_bad;

  always_comb begin
    for (int i = 0; i < NREQ; i++) begin
      // Under static dealing the slot's replica *and* its position within that
      // replica are both fixed at elaboration, so this is a wire, not a mux.
      automatic int r = (DEAL_STATIC != 0) ? (i / MEM_NREQ) : int'(slot_rep_q[i]);
      automatic int j = (DEAL_STATIC != 0) ? (i % MEM_NREQ) : i;
      req_rdata[i]  = rep_rdata[r][j];
      // A slot that could not be dealt to any replica returns no data; the
      // overflow flag is what reports it, not a silently wrong value.
      req_rvalid[i] = rep_rvalid[r][j] & ~slot_over_q[i];
    end
  end

endmodule
