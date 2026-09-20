// ---------------------------------------------------------------------------
// Self-checking SystemVerilog testbench for bf_pool, for Vivado xsim.
//
// Same three questions as the Verilator bench, in a form xsim can run:
//   1. every physical word round-trips through the banked/replicated topology;
//   2. a concurrent request set the compiler would call legal is served in one
//      cycle with no overflow;
//   3. demand the compiler promised would not occur is reported rather than
//      silently mis-served.
//
// Override the parameters to cover any topology the planner emits, e.g.
//     set_property generic {DEPTH=128 BANKS=16 REPLICAS=4 BANK_FN=1 POLICY=1 NREQ=8} [get_filesets sim_1]
// ---------------------------------------------------------------------------
`timescale 1ns/1ps

module tb_bf_pool_sv;

  parameter int WIDTH    = 32;
  parameter int DEPTH    = 64;
  parameter int BANKS    = 4;
  parameter int REPLICAS = 1;
  parameter int BANK_FN  = 0;   // 0 = cyclic_mod, 1 = xor_fold
  parameter int POLICY   = 0;   // 0 = none, 1 = read_only, 2 = broadcast
  parameter int NREQ     = 4;
  parameter int ROUTING  = 0;   // 0 = crossbar, 1 = rotate, 2 = stride
  parameter int RUNS     = 1;   // structured routers: run windows in use
  parameter int STRIDE0  = 1;   // stride mode: each window's wired stride
  parameter int STRIDE1  = 1;
  parameter int PIPELINE_REQ = 0;  // register at the bank inputs: +1 read cycle
  parameter int DEAL_STATIC  = 0;  // deal reads to replicas by source

  localparam int PA_W = bf_pkg::bf_aw(DEPTH);

  logic clk = 0, rst_n = 0, init_mode = 0;
  logic [NREQ-1:0]  req_valid, req_we, req_rvalid;
  logic [PA_W-1:0]  req_addr [NREQ];
  logic [WIDTH-1:0] req_wdata[NREQ], req_rdata[NREQ];
  logic overflow, illegal_write, pattern_violation;

  int errors = 0;

  always #5 clk = ~clk;   // 100 MHz, matching the Nexys A7 oscillator

  bf_pool #(
    .WIDTH(WIDTH), .DEPTH(DEPTH), .BANKS(BANKS), .REPLICAS(REPLICAS),
    .BANK_FN(BANK_FN), .POLICY(POLICY), .NREQ(NREQ), .ROUTING(ROUTING),
    .RUNS(RUNS), .STRIDE0(STRIDE0), .STRIDE1(STRIDE1),
    .PIPELINE_REQ(PIPELINE_REQ), .DEAL_STATIC(DEAL_STATIC)
  ) dut (
    .clk(clk), .rst_n(rst_n), .init_mode(init_mode),
    .req_valid(req_valid), .req_we(req_we),
    .req_addr(req_addr), .req_wdata(req_wdata),
    .req_rdata(req_rdata), .req_rvalid(req_rvalid),
    .bank_overflow(overflow), .illegal_write(illegal_write),
    .pattern_violation(pattern_violation)
  );

  // Does bank(base + k*S) form the arithmetic progression the stride router
  // assumes, for every base?  True for cyclic_mod; xor_fold folds quotient bits
  // back into the index and breaks it for most strides.  This is the condition
  // the compiler must prove before choosing stride routing, and the bench holds
  // the RTL to exactly that line -- accept when it holds, refuse when it does
  // not, never mis-serve.
  function automatic bit stride_is_ap(input int stride);
    int d, s0;
    begin
      stride_is_ap = 1'b1;
      if (BANKS <= 1) return 1'b1;
      d = stride % BANKS;
      for (int base = 0; base + (BANKS - 1) * stride < DEPTH; base++) begin
        s0 = bank_of(base);
        for (int k = 0; k < BANKS; k++)
          if (bank_of(base + k * stride) != ((s0 + k * d) % BANKS))
            stride_is_ap = 1'b0;
      end
    end
  endfunction

  // Advance far enough for a request on the inputs to have returned. A
  // registered bank input buys timing at the cost of one more cycle, so the
  // request is held steady across it -- re-issuing the same read, which returns
  // the same data.
  task automatic settle();
    for (int e = 0; e <= PIPELINE_REQ; e++) @(posedge clk);
  endtask

  task automatic clear_reqs();
    req_valid = '0; req_we = '0;
    for (int i = 0; i < NREQ; i++) begin req_addr[i] = '0; req_wdata[i] = '0; end
  endtask

  task automatic chk(input bit cond, input string what,
                        input longint got = 0, input longint want = 0);
    if (!cond) begin
      $display("  FAIL: %s (got %0d want %0d)", what, got, want);
      errors++;
    end
  endtask

  function automatic int bank_of(input int addr);
    return int'(bf_pkg::bf_bank_index(addr, BANKS, BANK_FN));
  endfunction

  initial begin
    automatic bit read_only_mirror = (POLICY == 1) && (REPLICAS > 1);
    automatic int per_bank [BANKS];
    automatic int chosen [$];
    automatic int same [$];

    $display("tb_bf_pool_sv  DEPTH=%0d BANKS=%0d REPLICAS=%0d NREQ=%0d BANK_FN=%0d POLICY=%0d",
             DEPTH, BANKS, REPLICAS, NREQ, BANK_FN, POLICY);

    clear_reqs();
    repeat (3) @(posedge clk);
    rst_n = 1;
    @(posedge clk);

    // A READ_ONLY mirror takes no writes in the timed region but is filled
    // beforehand by DMA; init_mode models that fill.
    init_mode = read_only_mirror;

    // ---- 1. write every word ---------------------------------------------
    for (int a = 0; a < DEPTH; a++) begin
      clear_reqs();
      req_valid[0] = 1'b1; req_we[0] = 1'b1;
      req_addr[0]  = PA_W'(a);
      req_wdata[0] = WIDTH'(32'hA500_0000 + a);
      @(posedge clk);
    end
    clear_reqs(); init_mode = 0; @(posedge clk);

    // ---- 2. read every word back -----------------------------------------
    for (int a = 0; a < DEPTH; a++) begin
      clear_reqs();
      req_valid[0] = 1'b1; req_we[0] = 1'b0; req_addr[0] = PA_W'(a);
      settle();
      #1;
      chk(req_rvalid[0] === 1'b1, "rvalid on single read", req_rvalid[0], 1);
      chk(req_rdata[0] === WIDTH'(32'hA500_0000 + a), "single-word round trip",
             req_rdata[0], 32'hA500_0000 + a);
      if (errors > 8) break;
    end
    clear_reqs(); @(posedge clk);
    $display("  [1,2] round-trip over %0d words: %s", DEPTH, (errors != 0) ? "FAIL" : "ok");

    // ---- 3. a legal concurrent set ---------------------------------------
    begin
      automatic int err0 = errors;
      for (int b = 0; b < BANKS; b++) per_bank[b] = 0;
      chosen.delete();
      if (ROUTING != 0) begin
        // A structured router accepts exactly one run at its wired stride,
        // filling run window 0 (slots 0..BANKS-1).
        for (int i = 0; i < NREQ && i < BANKS && i * STRIDE0 < DEPTH; i++)
          chosen.push_back(i * STRIDE0);
      end else begin
        for (int a = 0; a < DEPTH && chosen.size() < NREQ; a++) begin
          automatic int b = bank_of(a);
          if (per_bank[b] < 2 * REPLICAS) begin per_bank[b]++; chosen.push_back(a); end
        end
      end
      clear_reqs();
      foreach (chosen[i]) begin
        req_valid[i] = 1'b1;
        req_addr[i]  = PA_W'(chosen[i]);
      end
      settle();
      #1;
      if (ROUTING != 2 || stride_is_ap(STRIDE0)) begin
        chk(overflow === 1'b0, "no overflow on a legal concurrent set", overflow, 0);
        chk(pattern_violation === 1'b0, "declared-stride run accepted",
            pattern_violation, 0);
        foreach (chosen[i])
          chk(req_rdata[i] === WIDTH'(32'hA500_0000 + chosen[i]), "concurrent read data",
                 req_rdata[i], 32'hA500_0000 + chosen[i]);
      end else begin
        chk(pattern_violation === 1'b1, "non-progression stride refused",
            pattern_violation, 1);
      end
      clear_reqs(); @(posedge clk);
      $display("  [3] %0d concurrent legal reads: %s", chosen.size(),
               (errors > err0) ? "FAIL" : "ok");
    end

    // ---- 4. deliberately over-subscribe one bank -------------------------
    if (ROUTING == 0 && NREQ > 2 * REPLICAS) begin
      automatic int err0 = errors;
      automatic int served = 0;
      same.delete();
      for (int a = 0; a < DEPTH && same.size() < NREQ; a++)
        if (bank_of(a) == 0) same.push_back(a);
      if (same.size() >= NREQ) begin
        clear_reqs();
        foreach (same[i]) begin req_valid[i] = 1'b1; req_addr[i] = PA_W'(same[i]); end
        settle();
        #1;
        chk(overflow === 1'b1, "overflow flagged on an illegal set", overflow, 1);
        // Reporting is half of it: a refused slot must not also claim to have
        // returned data. The bank has 2*REPLICAS ports, so exactly that many
        // of these are served. Mirrors test 4 in tb_bf_pool.cpp -- the refusal
        // moved from bf_pool into bf_banked_mem, and this is what pins it.
        served = 0;
        for (int i = 0; i < NREQ; i++) if (req_rvalid[i]) served++;
        chk(served == 2 * REPLICAS, "only the available ports return data",
            served, 2 * REPLICAS);
        $display("  [4] illegal %0d-way same-bank read detected, %0d/%0d served: %s",
                 NREQ, served, NREQ, (errors > err0) ? "FAIL" : "ok");
      end
      clear_reqs(); @(posedge clk);
    end

    // ---- 4b. a structured router must refuse a set it cannot route -------
    // Its speed comes from assuming the pattern; §24.3 says assert the
    // assumption rather than trust it.
    if (ROUTING != 0 && BANKS > 2 && NREQ > 1) begin
      automatic int err0 = errors;
      clear_reqs();
      req_valid[0] = 1'b1; req_addr[0] = '0;
      // Slot 1 is placed in the wrong bank for the declared stride.
      req_valid[1] = 1'b1;
      req_addr[1]  = PA_W'((STRIDE0 + 1) % DEPTH);
      settle();
      #1;
      chk(pattern_violation === 1'b1, "off-stride set flagged by the router",
          pattern_violation, 1);
      clear_reqs(); @(posedge clk);
      $display("  [4b] off-stride set rejected: %s",
               (errors > err0) ? "FAIL" : "ok");
    end

    // ---- 4c. the stride router's claim, over every base ------------------
    // The permutation is fixed and the rotation amount is the only runtime
    // input, so the run must be served at *every* base -- which is what
    // separates a working permutation from one that happens to be right at 0.
    if (ROUTING == 2 && BANKS > 1 && stride_is_ap(STRIDE0)
        && BANKS * STRIDE0 < DEPTH) begin
      automatic int err0 = errors;
      for (int base = 0; base < BANKS
                         && base + (BANKS - 1) * STRIDE0 < DEPTH; base++) begin
        clear_reqs();
        for (int i = 0; i < BANKS && i < NREQ; i++) begin
          req_valid[i] = 1'b1;
          req_addr[i]  = PA_W'(base + i * STRIDE0);
        end
        settle();
        #1;
        chk(pattern_violation === 1'b0, "stride run accepted at this base",
            pattern_violation, 0);
        chk(overflow === 1'b0, "stride run hits distinct banks", overflow, 0);
        for (int i = 0; i < BANKS && i < NREQ; i++)
          chk(req_rdata[i] === WIDTH'(32'hA500_0000 + base + i * STRIDE0),
              "stride run data", req_rdata[i],
              32'hA500_0000 + base + i * STRIDE0);
        if (errors > err0 + 8) break;
      end
      clear_reqs(); @(posedge clk);
      $display("  [4c] stride-%0d run over every base: %s", STRIDE0,
               (errors > err0) ? "FAIL" : "ok");
    end

    // ---- 5. a write to a READ_ONLY mirror --------------------------------
    if (read_only_mirror) begin
      automatic int err0 = errors;
      clear_reqs();
      req_valid[0] = 1'b1; req_we[0] = 1'b1; req_addr[0] = '0; req_wdata[0] = WIDTH'(42);
      settle();
      #1;
      chk(illegal_write === 1'b1, "write to READ_ONLY mirror flagged", illegal_write, 1);
      clear_reqs(); @(posedge clk);
      $display("  [5] write to READ_ONLY mirror rejected: %s",
               (errors > err0) ? "FAIL" : "ok");
    end

    if (errors == 0) $display("PASSED: 0 failures");
    else             $display("FAILED: %0d failure(s)", errors);
    $finish;
  end

endmodule
