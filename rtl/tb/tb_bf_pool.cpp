// ---------------------------------------------------------------------------
// Verilator testbench for bf_pool.
//
// The point of this bench is not "does the RAM store bytes" -- it is whether
// the hardware realises the *same* memory the compiler proved legal.  So it
// checks three things:
//
//   1. every physical word round-trips through the banked/replicated topology;
//   2. concurrent requests that the compiler would call legal are all served
//      in one cycle, with no overflow;
//   3. demand the compiler promised would not occur is *reported*, not
//      silently mis-served -- the "trust but assert" rule of §24.3.
//
// Pool geometry is supplied by -G overrides at verilation time so one bench
// covers every topology the planner can emit.
// ---------------------------------------------------------------------------
#include "Vbf_pool.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

static Vbf_pool* dut;
static vluint64_t main_time = 0;
double sc_time_stamp() { return main_time; }

// One rising edge. Registered outputs (rdata, rvalid, the overflow flags) are
// valid immediately after this returns: bf_pool's read path is combinational
// off the BRAM output register, so the data for a request issued into this
// edge is observable on the far side of it.
static void tick() {
  dut->clk = 0; dut->eval();
  dut->clk = 1; dut->eval();
  main_time++;
}

#ifndef PIPELINE_REQ
#define PIPELINE_REQ 0
#endif
#ifndef DEAL_STATIC
#define DEAL_STATIC 0
#endif

// Advance far enough for a request presented on the inputs to have come back.
// A registered bank input (PIPELINE_REQ) buys timing at the cost of one more
// cycle, so the bench holds the request steady across it -- re-issuing the same
// read, which returns the same data.
static void settle() { for (int e = 0; e <= PIPELINE_REQ; e++) tick(); }

static void clear_reqs() {
  dut->req_valid = 0;
  dut->req_we    = 0;
  for (int i = 0; i < NREQ; i++) { dut->req_addr[i] = 0; dut->req_wdata[i] = 0; }
}

// Mirror of bf_pkg::bf_bank_index / memory_library.py::bank_index
static int aw(int n) { int w = 1; while ((1 << w) < n) w++; return n <= 1 ? 1 : w; }
static int bank_index(int addr, int banks, int fn) {
  if (banks <= 1) return 0;
  int logb = aw(banks), mask = banks - 1;
  int lo = addr & mask, hi = (addr >> logb) & mask;
  return (fn == 1) ? (lo ^ hi) : lo;
}

// Does bank(base + k*S) form the arithmetic progression the stride router
// assumes, for every base the bench will use?  True for cyclic_mod, where
// bank = addr mod B and the progression is exact.  xor_fold folds quotient
// bits back into the bank index, which breaks the progression for most
// strides -- so this is the condition the compiler must check before it may
// choose stride routing, and the bench holds the RTL to exactly that line.
static bool stride_is_ap(int stride, int banks, int fn, int depth) {
  if (banks <= 1) return true;
  int d = stride % banks;
  for (int base = 0; base + (banks - 1) * stride < depth; base++) {
    int s0 = bank_index(base, banks, fn);
    for (int k = 0; k < banks; k++)
      if (bank_index(base + k * stride, banks, fn) != ((s0 + k * d) % banks))
        return false;
  }
  return true;
}

static int failures = 0;
static void check(bool cond, const char* what, long got = 0, long want = 0) {
  if (!cond) { printf("  FAIL: %s (got %ld want %ld)\n", what, got, want); failures++; }
}

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  dut = new Vbf_pool;

  printf("bf_pool  DEPTH=%d BANKS=%d REPLICAS=%d NREQ=%d BANK_FN=%d POLICY=%d"
         " ROUTING=%d RUNS=%d STRIDE=%d/%d\n",
         DEPTH, BANKS, REPLICAS, NREQ, BANK_FN, POLICY, ROUTING, RUNS,
         STRIDE0, STRIDE1);

  dut->rst_n = 0; dut->init_mode = 0; clear_reqs(); tick(); tick();
  dut->rst_n = 1; tick();

  // A READ_ONLY mirror takes no writes during the timed region, but is filled
  // beforehand by DMA -- exactly the assumption the results record. init_mode
  // models that fill, so every topology can be data-checked.
  const bool read_only_mirror = (POLICY == 1 && REPLICAS > 1);
  const bool writable = true;
  dut->init_mode = read_only_mirror ? 1 : 0;

  // ---- 1. write every word, one per cycle -------------------------------
  if (writable) {
    for (int a = 0; a < DEPTH; a++) {
      clear_reqs();
      dut->req_valid = 1; dut->req_we = 1;
      dut->req_addr[0] = a; dut->req_wdata[0] = 0xA5000000u + a;
      tick();
    }
    clear_reqs(); dut->init_mode = 0; tick();

    // ---- 2. read every word back ----------------------------------------
    for (int a = 0; a < DEPTH; a++) {
      clear_reqs();
      dut->req_valid = 1; dut->req_we = 0; dut->req_addr[0] = a;
      settle();                                  // edge captures the request
      check((dut->req_rvalid & 1) != 0, "rvalid on single read",
            dut->req_rvalid & 1, 1);
      check(dut->req_rdata[0] == (vluint32_t)(0xA5000000u + a),
            "single-word round trip", dut->req_rdata[0], 0xA5000000u + a);
      if (failures > 8) break;
    }
    clear_reqs(); tick();
    printf("  [1,2] round-trip over %d words: %s\n", DEPTH, failures ? "FAIL" : "ok");
  } else {
    printf("  [1,2] skipped: READ_ONLY mirror accepts no writes\n");
  }

  // ---- 3. concurrent legal reads --------------------------------------
  // A unit-stride run: legal for the crossbar, and the *only* thing the
  // rotation router accepts, so both modes are exercised on the same set.
  {
    int before = failures;
    std::vector<int> addrs;
    if (ROUTING != 0) {
      // Run 0 occupies slots 0..BANKS-1 at STRIDE0; run 1 (if any) follows at
      // STRIDE1 from an unrelated base.
      for (int i = 0; i < NREQ && i < BANKS; i++) {
        int a = i * STRIDE0;
        if (a >= DEPTH) break;
        addrs.push_back(a);
      }
    } else {
      std::vector<int> per_bank(BANKS, 0);
      for (int a = 0; a < DEPTH && (int)addrs.size() < NREQ; a++) {
        int b = bank_index(a, BANKS, BANK_FN);
        if (per_bank[b] < 2 * REPLICAS) { per_bank[b]++; addrs.push_back(a); }
      }
    }
    clear_reqs();
    for (size_t i = 0; i < addrs.size(); i++) {
      dut->req_valid |= (1u << i);
      dut->req_addr[i] = addrs[i];
    }
    settle();
    const bool ap = (ROUTING != 2) || stride_is_ap(STRIDE0, BANKS, BANK_FN, DEPTH);
    if (ap) {
      check(dut->bank_overflow == 0, "no overflow on a legal concurrent set",
            dut->bank_overflow, 0);
      check(dut->pattern_violation == 0, "declared-stride run accepted",
            dut->pattern_violation, 0);
      if (writable) {
        for (size_t i = 0; i < addrs.size(); i++) {
          check(dut->req_rdata[i] == (vluint32_t)(0xA5000000u + addrs[i]),
                "concurrent read data", dut->req_rdata[i], 0xA5000000u + addrs[i]);
        }
      }
    } else {
      // The bank function does not turn this stride into a progression, so the
      // router must refuse it rather than mis-serve it.
      check(dut->pattern_violation != 0, "non-progression stride refused",
            dut->pattern_violation, 1);
    }
    printf("  [3] %zu concurrent reads (%s): %s\n", addrs.size(),
           ap ? "progression" : "refused, as expected",
           failures > before ? "FAIL" : "ok");
  }

  // ---- 4. over-subscribe one bank on purpose ----------------------------
  // Every request aimed at the same bank. With NREQ > 2*REPLICAS the
  // compiler's guarantee is broken and the hardware must say so. Only the
  // crossbar arbitrates; the rotation router reports this as a pattern
  // violation instead, which test 6 covers.
  if (ROUTING == 0 && NREQ > 2 * REPLICAS) {
    int before = failures;
    std::vector<int> same;
    for (int a = 0; a < DEPTH && (int)same.size() < NREQ; a++)
      if (bank_index(a, BANKS, BANK_FN) == 0) same.push_back(a);
    if ((int)same.size() >= NREQ) {
      clear_reqs();
      for (int i = 0; i < NREQ; i++) { dut->req_valid |= (1u << i); dut->req_addr[i] = same[i]; }
      settle();
      check(dut->bank_overflow != 0, "overflow flagged on an illegal set",
            dut->bank_overflow, 1);
      // Reporting is half of it: a slot the hardware refused must not also
      // claim to have returned data. The bank has 2*REPLICAS ports, so exactly
      // that many of these requests are served and the rest must come back
      // with rvalid low. This check is why the refusal can live inside
      // bf_banked_mem -- it used to be made in bf_pool, ahead of the routing
      // network, and that placement was the design's critical path in v6.
      int served = 0;
      for (int i = 0; i < NREQ; i++)
        if (dut->req_rvalid & (1u << i)) served++;
      check(served == 2 * REPLICAS, "only the available ports return data",
            served, 2 * REPLICAS);
      printf("  [4] illegal %d-way same-bank read detected, %d/%d served: %s\n",
             NREQ, served, NREQ, failures > before ? "FAIL" : "ok");
    }
    clear_reqs(); tick(); tick();
  }

  // ---- 4b. static per-source dealing ------------------------------------
  // The case this exists for: a pool read by more sources than one memory has
  // run windows.  Dealt by bank-hit rank, those sources interleave and nothing
  // is a progression any more, so the pool needs a crossbar however many
  // mirrors it has.  Dealt statically, replica r owns slots
  // [r*2*BANKS, (r+1)*2*BANKS) and sees whole lane vectors, so every replica
  // routes by rotation and all REPLICAS*2*BANKS requests are served at once.
  if (DEAL_STATIC && ROUTING != 0 && NREQ <= REPLICAS * 2 * BANKS) {
    int before = failures;
    const int windows = NREQ / BANKS;          // 2 per replica, in slot order
    std::vector<int> addrs(NREQ, -1);
    bool fits = (NREQ % BANKS == 0);
    for (int w = 0; w < windows && fits; w++) {
      const int stride = (w % 2 == 0) ? STRIDE0 : STRIDE1;
      for (int k = 0; k < BANKS; k++) {
        // Bases spaced a whole window apart so no two slots share an address
        // and the per-slot data check below is meaningful.
        int a = w * BANKS * 8 + k * stride;
        if (a >= DEPTH) { fits = false; break; }
        addrs[w * BANKS + k] = a;
      }
    }
    if (fits) {
      clear_reqs();
      for (int i = 0; i < NREQ; i++) {
        dut->req_valid |= (1u << i);
        dut->req_addr[i] = addrs[i];
      }
      settle();
      const bool ap0 = (ROUTING != 2) || stride_is_ap(STRIDE0, BANKS, BANK_FN, DEPTH);
      const bool ap1 = (ROUTING != 2) || windows < 2
                       || stride_is_ap(STRIDE1, BANKS, BANK_FN, DEPTH);
      if (ap0 && ap1) {
        check(dut->pattern_violation == 0, "static deal: every window accepted",
              dut->pattern_violation, 0);
        check(dut->bank_overflow == 0, "static deal: no overflow",
              dut->bank_overflow, 0);
        int served = 0;
        for (int i = 0; i < NREQ; i++) if (dut->req_rvalid & (1u << i)) served++;
        check(served == NREQ, "static deal: every request served in one cycle",
              served, NREQ);
        if (writable) {
          for (int i = 0; i < NREQ; i++)
            check(dut->req_rdata[i] == (vluint32_t)(0xA5000000u + addrs[i]),
                  "static deal: data follows the slot to its replica",
                  dut->req_rdata[i], 0xA5000000u + addrs[i]);
        }
      }
      printf("  [4b] static deal, %d windows over %d replicas: %s\n",
             windows, REPLICAS, failures > before ? "FAIL" : "ok");
    } else {
      printf("  [4b] static deal: geometry does not fit DEPTH, skipped\n");
    }
    clear_reqs(); tick(); tick();
  }

  // ---- 5. a write to a READ_ONLY mirror must be reported ----------------
  if (POLICY == 1 && REPLICAS > 1) {
    int before = failures;
    clear_reqs();
    dut->req_valid = 1; dut->req_we = 1; dut->req_addr[0] = 0; dut->req_wdata[0] = 42;
    settle();
    check(dut->illegal_write != 0, "write to READ_ONLY mirror flagged",
          dut->illegal_write, 1);
    printf("  [5] write to READ_ONLY mirror rejected: %s\n",
           failures > before ? "FAIL" : "ok");
  }

  // ---- 6. rotate mode must reject a non-unit-stride set -----------------
  // The router's speed comes from assuming the pattern; §24.3 says assert it
  // rather than trust it, so a scattered set must be reported.
  if (ROUTING != 0 && BANKS > 1 && NREQ > 1) {
    int before = failures;
    clear_reqs();
    for (int i = 0; i < NREQ && i < 2; i++) {
      dut->req_valid |= (1u << i);
      // slot 1 deliberately lands in the wrong bank for a stride-1 run
      dut->req_addr[i] = (i == 0) ? 0 : (BANKS > 2 ? 2 : 0);
    }
    settle();
    check(dut->pattern_violation != 0, "scattered set flagged by the router",
          dut->pattern_violation, 1);
    printf("  [6] non-unit-stride set rejected: %s\n",
           failures > before ? "FAIL" : "ok");
    clear_reqs(); tick();
  }

  // ---- 7. two independent runs (RUNS=2) --------------------------------
  // The shared-tensor case: two operations each issuing their own unit-stride
  // run at unrelated bases, in the same cycle. This is what previously forced
  // the full crossbar; with one rotation per run it must be served correctly.
  // BANKS==1 is exempt: with a single bank there is no distribution to
  // violate, so any pair of addresses is legal by construction.
  if (ROUTING != 0 && BANKS > 1 && NREQ == 2 * BANKS && writable) {
    int before = failures;
    const int baseA = 0;
    const int baseB = (DEPTH >= BANKS * STRIDE1 + 3) ? 3 : 0;  // deliberately offset
    if (BANKS * STRIDE0 > DEPTH || BANKS * STRIDE1 + baseB > DEPTH) {
      printf("  [7] skipped: run does not fit in DEPTH\n");
      goto done_runs;
    }
    clear_reqs();
    for (int i = 0; i < BANKS; i++) {
      dut->req_valid |= (1u << i);
      dut->req_addr[i] = baseA + i * STRIDE0;
      dut->req_valid |= (1u << (BANKS + i));
      dut->req_addr[BANKS + i] = baseB + i * STRIDE1;
    }
    settle();
    if (RUNS == 2) {
      check(dut->pattern_violation == 0, "two runs accepted by the router",
            dut->pattern_violation, 0);
      check(dut->bank_overflow == 0, "two runs fit the ports",
            dut->bank_overflow, 0);
      for (int i = 0; i < BANKS; i++) {
        vluint32_t wa = 0xA5000000u + baseA + i * STRIDE0;
        vluint32_t wb = 0xA5000000u + baseB + i * STRIDE1;
        check(dut->req_rdata[i] == wa, "run A data", dut->req_rdata[i], wa);
        check(dut->req_rdata[BANKS + i] == wb, "run B data",
              dut->req_rdata[BANKS + i], wb);
      }
      printf("  [7] two independent runs at different bases: %s\n",
             failures > before ? "FAIL" : "ok");
    } else if (baseB != baseA) {
      // A single-run router given two runs must report it, not mis-serve.
      check(dut->pattern_violation != 0, "RUNS=1 rejects a second run",
            dut->pattern_violation, 1);
      printf("  [7] single-run router rejects two runs: %s\n",
             failures > before ? "FAIL" : "ok");
    }
    clear_reqs(); tick();
  }
done_runs:

  // ---- 8. the stride router's whole claim, checked directly -------------
  // A constant-stride run is routed by a fixed permutation in front of the
  // same barrel rotation, so it must be served for *every* base -- the
  // rotation amount is the only runtime input. Sweeping the base is what
  // distinguishes a working permutation from one that happens to be right at
  // base 0.  A stride sharing a factor with BANKS is not routable at all and
  // the elaboration guard in bf_banked_mem rejects it, so it never gets here.
  if (ROUTING == 2 && BANKS > 1 && writable && BANKS * STRIDE0 < DEPTH
      && stride_is_ap(STRIDE0, BANKS, BANK_FN, DEPTH)) {
    int before = failures;
    int bases_ok = 0;
    for (int base = 0; base < BANKS && base + (BANKS - 1) * STRIDE0 < DEPTH; base++) {
      clear_reqs();
      int n = 0;
      for (int i = 0; i < BANKS && i < NREQ; i++) {
        dut->req_valid |= (1u << i);
        dut->req_addr[i] = base + i * STRIDE0;
        n++;
      }
      settle();
      check(dut->pattern_violation == 0, "stride run accepted at this base",
            dut->pattern_violation, 0);
      check(dut->bank_overflow == 0, "stride run hits distinct banks",
            dut->bank_overflow, 0);
      for (int i = 0; i < n; i++) {
        vluint32_t want = 0xA5000000u + base + i * STRIDE0;
        check(dut->req_rdata[i] == want, "stride run data",
              dut->req_rdata[i], want);
      }
      bases_ok++;
      if (failures > before + 8) break;
    }
    clear_reqs(); tick();
    printf("  [8] stride-%d run over %d bases: %s\n", STRIDE0, bases_ok,
           failures > before ? "FAIL" : "ok");
  }

  dut->final();
  printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
  delete dut;
  return failures ? 1 : 0;
}
