`timescale 1ns/1ps
// ---------------------------------------------------------------------------
// One canonical true-dual-port block RAM.
//
// This is the whole point of the exercise, so the coding style is not
// incidental: it is the AMD UG901 true-dual-port template, written so that
// Vivado infers exactly one RAMB primitive group and nothing else.  §24.4:
//
//   "BarrierFlow emits memory RTL whose port structure is *explicit*, and then
//    checks the synthesized primitive count. It must not infer a conceptual
//    three-port RAM and hope the tool implements it cheaply."
//
// Read-during-write behaviour is READ_FIRST on each port.  The compiler treats
// a same-address read/write in one cycle as a port violation, so the returned
// value in that case is don't-care by construction -- but the mode still has to
// be *stated*, because it decides which primitive Vivado picks.
// ---------------------------------------------------------------------------
module bf_tdp_bram #(
    parameter int WIDTH = 32,
    parameter int DEPTH = 1024
) (
    input  logic                          clk,
    // Port A
    input  logic                          en_a,
    input  logic                          we_a,
    input  logic [bf_pkg::bf_aw(DEPTH)-1:0] addr_a,
    input  logic [WIDTH-1:0]              din_a,
    output logic [WIDTH-1:0]              dout_a,
    // Port B
    input  logic                          en_b,
    input  logic                          we_b,
    input  logic [bf_pkg::bf_aw(DEPTH)-1:0] addr_b,
    input  logic [WIDTH-1:0]              din_b,
    output logic [WIDTH-1:0]              dout_b
);

  // ram_style is asserted rather than left to inference heuristics: a pool the
  // planner costed in BRAM36 tiles must not quietly become distributed RAM,
  // or the predicted-vs-inferred comparison measures nothing.
  (* ram_style = "block" *) logic [WIDTH-1:0] mem [DEPTH];

  always_ff @(posedge clk) begin
    if (en_a) begin
      if (we_a) mem[addr_a] <= din_a;
      dout_a <= mem[addr_a];
    end
  end

  always_ff @(posedge clk) begin
    if (en_b) begin
      if (we_b) mem[addr_b] <= din_b;
      dout_b <= mem[addr_b];
    end
  end

endmodule
