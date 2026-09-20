`timescale 1ns/1ps
// ---------------------------------------------------------------------------
// Nexys A7-100T bring-up top for one BarrierFlow memory pool.
//
// Board bring-up harness.  Runs the same three checks the testbench does, in
// hardware, and reports on the LEDs -- so a pool that simulates correctly can
// be shown to also place, route, meet timing and function on a real XC7A100T.
//
// NOT USED FOR ANY RESULT IN THE PAPER.  Every figure reported is
// post-place-and-route, not measured on silicon; see the Limitations section.
// This file is the unused bring-up path, kept for completeness.
//
//   LED0  self test running
//   LED1  round-trip test passed
//   LED2  legal concurrent set served with no overflow
//   LED3  illegal set correctly flagged as overflow
//   LED4  illegal_write seen (expected only for READ_ONLY mirrors)
//   LED7  ALL PASS
//   LED15 FAIL
//
// Press BTNC to start. Override the generics to bring up a different pool.
// ---------------------------------------------------------------------------
module bf_nexys_a7_top #(
    parameter int WIDTH    = 32,
    parameter int DEPTH    = 1024,
    parameter int BANKS    = 4,
    parameter int REPLICAS = 1,
    parameter int BANK_FN  = 0,
    parameter int POLICY   = 0,
    parameter int ROUTING  = 0,   // 0 = crossbar, 1 = rotation, 2 = stride
    parameter int RUNS     = 1,   // structured routers: run windows (1 or 2)
    parameter int STRIDE0  = 1,   // stride mode: each window's wired stride
    parameter int STRIDE1  = 1,
    parameter int NREQ     = 4
) (
    input  logic        CLK100MHZ,
    input  logic        CPU_RESETN,   // active low
    input  logic        BTNC,         // start the self test
    output logic [15:0] LED
);

  localparam int PA_W = bf_pkg::bf_aw(DEPTH);

  logic rst_n;
  always_ff @(posedge CLK100MHZ) rst_n <= CPU_RESETN;

  logic [NREQ-1:0]  req_valid, req_we;
  /* verilator lint_off UNUSEDSIGNAL */
  // Only slot 0's response is checked word-by-word; the wide slots exist to
  // exercise the crossbar, and their correctness is covered by the overflow
  // flags rather than by comparing every lane.
  logic [NREQ-1:0]  rvalid;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [PA_W-1:0]  addr  [NREQ];
  logic [WIDTH-1:0] wdata [NREQ], rdata [NREQ];
  logic overflow, illegal_write, pattern_violation, init_mode;

  bf_pool #(
    .WIDTH(WIDTH), .DEPTH(DEPTH), .BANKS(BANKS), .REPLICAS(REPLICAS),
    .BANK_FN(BANK_FN), .POLICY(POLICY),
    .ROUTING(ROUTING), .RUNS(RUNS),
    .STRIDE0(STRIDE0), .STRIDE1(STRIDE1), .NREQ(NREQ)
  ) u_pool (
    .clk(CLK100MHZ), .rst_n(rst_n), .init_mode(init_mode),
    .req_valid(req_valid), .req_we(req_we),
    .req_addr(addr), .req_wdata(wdata),
    .req_rdata(rdata), .req_rvalid(rvalid),
    .bank_overflow(overflow), .illegal_write(illegal_write),
    .pattern_violation(pattern_violation)
  );

  typedef enum logic [2:0] {S_IDLE, S_FILL, S_READ, S_LEGAL, S_ILLEGAL, S_DONE} state_e;
  state_e state;

  logic [31:0]      idx;
  logic             pass_roundtrip, pass_legal, pass_illegal, failed, saw_illegal_w;
  logic             saw_pattern_bad;
  logic [WIDTH-1:0] expected;

  function automatic logic [WIDTH-1:0] pattern(input int a);
    return WIDTH'(32'hA500_0000 + a);
  endfunction

  always_ff @(posedge CLK100MHZ) begin
    if (!rst_n) begin
      state <= S_IDLE; idx <= '0; expected <= '0;
      pass_roundtrip <= 1'b0; pass_legal <= 1'b0; pass_illegal <= 1'b0;
      failed <= 1'b0; saw_illegal_w <= 1'b0; saw_pattern_bad <= 1'b0;
      req_valid <= '0; req_we <= '0; init_mode <= 1'b0;
      for (int i = 0; i < NREQ; i++) begin addr[i] <= '0; wdata[i] <= '0; end
    end else begin
      req_valid <= '0;
      req_we    <= '0;
      if (illegal_write)     saw_illegal_w   <= 1'b1;
      if (pattern_violation) saw_pattern_bad <= 1'b1;

      case (state)
        S_IDLE: if (BTNC) begin
          idx <= '0; failed <= 1'b0; saw_illegal_w <= 1'b0; saw_pattern_bad <= 1'b0;
          pass_roundtrip <= 1'b0; pass_legal <= 1'b0; pass_illegal <= 1'b0;
          // A READ_ONLY mirror is filled through the DMA path, not by the kernel.
          init_mode <= (POLICY == 1) && (REPLICAS > 1);
          state <= S_FILL;
        end

        S_FILL: begin
          req_valid[0] <= 1'b1;
          req_we[0]    <= 1'b1;
          addr[0]      <= PA_W'(idx);
          wdata[0]     <= pattern(int'(idx));
          if (idx == DEPTH - 1) begin idx <= '0; init_mode <= 1'b0; state <= S_READ; end
          else idx <= idx + 1;
        end

        S_READ: begin
          req_valid[0] <= 1'b1;
          req_we[0]    <= 1'b0;
          addr[0]      <= PA_W'(idx);
          expected     <= pattern(int'(idx));
          // Check the response to the request issued on the previous cycle.
          if (idx != 0 && (!rvalid[0] || rdata[0] != expected)) failed <= 1'b1;
          if (idx == DEPTH - 1) begin
            pass_roundtrip <= ~failed;
            idx <= '0; state <= S_LEGAL;
          end else idx <= idx + 1;
        end

        S_LEGAL: begin
          // One request per bank: within capacity by construction.
          for (int i = 0; i < NREQ; i++) begin
            req_valid[i] <= 1'b1;
            req_we[i]    <= 1'b0;
            addr[i]      <= PA_W'(i);
          end
          idx <= idx + 1;
          if (idx == 3) begin
            pass_legal <= ~overflow;
            if (overflow) failed <= 1'b1;
            idx <= '0; state <= S_ILLEGAL;
          end
        end

        S_ILLEGAL: begin
          // Every request to bank 0. Beyond capacity when NREQ > 2*REPLICAS,
          // so the pool must raise bank_overflow rather than mis-serve.
          for (int i = 0; i < NREQ; i++) begin
            req_valid[i] <= 1'b1;
            req_we[i]    <= 1'b0;
            addr[i]      <= PA_W'(i * BANKS);
          end
          idx <= idx + 1;
          if (idx == 3) begin
            pass_illegal <= (NREQ > 2 * REPLICAS) ? overflow : 1'b1;
            idx <= '0; state <= S_DONE;
          end
        end

        S_DONE: if (!BTNC) state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end

  always_comb begin
    LED     = '0;
    LED[0]  = (state != S_IDLE);
    LED[1]  = pass_roundtrip;
    LED[2]  = pass_legal;
    LED[3]  = pass_illegal;
    LED[4]  = saw_illegal_w;
    // Rotate mode only: the addresses were not the run the compiler promised.
    LED[5]  = saw_pattern_bad;
    LED[7]  = pass_roundtrip & pass_legal & pass_illegal & ~failed & ~saw_pattern_bad;
    LED[15] = failed;
  end

endmodule
