`timescale 1ns/1ps
// ---------------------------------------------------------------------------
// BarrierFlow RTL support package.
//
// Bank functions here MUST agree bit-for-bit with
// barrierflow/models/memory_library.py :: bank_index / local_bank_address,
// because the compiler proves legality against those and the hardware then
// has to realise the same mapping.  The Python side is the specification;
// this is the implementation of it.
// ---------------------------------------------------------------------------
package bf_pkg;

  /* verilator lint_off UNUSEDPARAM */
  // Bank function selector, matching MemoryPlan.bank_function.
  // Plain integers rather than an enum: enum-typed module parameters do not
  // survive `-G` overrides or Vivado generics reliably, and every one of these
  // is set from the generated plan package.
  localparam int BF_CYCLIC_MOD = 0;  // bank = addr mod B  (bit select for pow2 B)
  localparam int BF_XOR_FOLD   = 1;  // bank = low ^ quotient (breaks pow2 strides)
  localparam int BF_LINEAR     = 2;  // B == 1

  // Request-routing network. The compiler picks this from the access pattern:
  // a pool whose every access is a unit-stride run of consecutive addresses
  // needs only a rotation, because slot i then always lands in bank
  // (S + i) mod B for one shared S. Anything else needs the general crossbar.
  // Synthesis round v0 measured the crossbar at 21,552 LUTs for 16 banks x 16
  // requests; the rotation is O(log B) muxes per element instead of O(B).
  localparam int BF_ROUTE_CROSSBAR = 0;
  localparam int BF_ROUTE_ROTATE   = 1;
  // Constant-stride routing.  When a run reads addr = base + k*S for a stride
  // S fixed at compile time with gcd(S, B) = 1, slot k lands in bank
  // (base + k*S) mod B.  That map is a fixed permutation of the banks composed
  // with the same runtime rotation the ROTATE case already needs -- and a
  // fixed permutation is wiring, so this costs nothing beyond the rotation.
  // ROTATE is exactly this with S = 1.
  localparam int BF_ROUTE_STRIDE   = 2;

  // Replication coherence policy, matching ReplicationPolicy in Python.
  localparam int BF_REP_NONE      = 0;
  localparam int BF_REP_READ_ONLY = 1;  // mirrors accept no writes at all
  localparam int BF_REP_BROADCAST = 2;  // every write lands in every replica
  /* verilator lint_on UNUSEDPARAM */

  // clog2 that returns 1 for n<=1 so address vectors are never zero-width.
  function automatic int unsigned bf_aw(input int unsigned n);
    int unsigned w;
    begin
      w = 1;
      while ((1 << w) < n) w++;
      bf_aw = (n <= 1) ? 1 : w;
    end
  endfunction

  // pi_t : physical word address -> bank index.
  // Power-of-two BANKS only, which is what restricts B to {1,2,4,8,16} in the
  // planner: cyclic modulo then costs nothing but a bit select.
  function automatic int unsigned bf_bank_index(
      input int unsigned addr, input int unsigned banks, input int fn);
    int unsigned logb, mask, lo, hi;
    begin
      if (banks <= 1) begin
        bf_bank_index = 0;
      end else begin
        logb = bf_aw(banks);
        mask = banks - 1;
        lo   = addr & mask;
        hi   = (addr >> logb) & mask;
        bf_bank_index = (fn == BF_XOR_FOLD) ? (lo ^ hi) : lo;
      end
    end
  endfunction

  // Modular inverse of `d` mod `banks`, for power-of-two `banks` and odd `d`.
  // Used at elaboration time to build the stride router's fixed permutation:
  // bank b is fed by slot (b - base)*d^-1 mod B.  Returns 0 when d is not
  // invertible, which the caller must treat as "this stride is not routable"
  // -- gcd(S, B) > 1 means the run collapses onto B/gcd distinct banks and no
  // permutation network can separate it.
  function automatic int unsigned bf_mod_inv(
      input int unsigned d, input int unsigned banks);
    int unsigned k, dm;
    begin
      bf_mod_inv = 0;
      if (banks <= 1) begin
        bf_mod_inv = 0;
      end else begin
        dm = d % banks;
        for (k = 0; k < banks; k++)
          if (((k * dm) % banks) == 1) bf_mod_inv = k;
      end
    end
  endfunction

  // h_t : physical word address -> address within its bank.
  // Both supported mappings use the quotient, so this is one right shift.
  function automatic int unsigned bf_local_addr(
      input int unsigned addr, input int unsigned banks);
    begin
      bf_local_addr = (banks <= 1) ? addr : (addr >> bf_aw(banks));
    end
  endfunction

endpackage
