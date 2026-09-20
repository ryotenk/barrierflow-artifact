`timescale 1ns/1ps
// Combinational probe exposing pi_t and h_t so the RTL mapping can be checked
// against the Python model that the compiler's legality proof is built on.
// If these two ever disagree, every "no bank exceeds its ports" proof the
// planner produced is void in hardware -- so this equivalence is not a nicety.
module bf_bank_probe
  import bf_pkg::*;
#(
    parameter int BANKS   = 4,
    parameter int BANK_FN = 0
) (
    input  logic [31:0] addr,
    output logic [31:0] bank,
    output logic [31:0] local_addr
);
  always_comb begin
    bank       = 32'(bf_bank_index(addr, BANKS, BANK_FN));
    local_addr = 32'(bf_local_addr(addr, BANKS));
  end
endmodule
