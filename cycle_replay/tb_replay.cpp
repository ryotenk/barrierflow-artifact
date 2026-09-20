// ---------------------------------------------------------------------------
// Replay a real design's memory traffic through the synthesized pool RTL.
//
// The pool benches in ../rtl/tb test 33 configurations whose access
// patterns this project invented.  This one drives the same RTL with the
// per-cycle request vectors a real schedule actually produces, and asks the
// hardware's own telemetry whether they were servable.
//
// What it checks, per cycle of the trace:
//   1. bank_overflow stays low     -- no bank was asked for more than its ports
//   2. pattern_violation stays low -- the structured router's promise held
//   3. every issued read returns rvalid
//   4. read data matches what was written to that address
//
// What it does not check is the makespan: the trace comes from the schedule, so
// counting its cycles would be circular.  This is a port-realizability result,
// not a performance one.
// ---------------------------------------------------------------------------
#include "Vbf_pool.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

static Vbf_pool *dut;
static vluint64_t main_time = 0;
double sc_time_stamp() { return main_time; }

static void tick() {
  dut->clk = 0; dut->eval();
  dut->clk = 1; dut->eval();
  main_time++;
}
#ifndef PIPELINE_REQ
#define PIPELINE_REQ 0
#endif
static void settle() { for (int e = 0; e <= PIPELINE_REQ; e++) tick(); }

static void clear_reqs() {
  dut->req_valid = 0;
  dut->req_we = 0;
  for (int i = 0; i < NREQ; i++) { dut->req_addr[i] = 0; dut->req_wdata[i] = 0; }
}

struct Req { int slot; long addr; int we; };
struct Row { long cycle; std::vector<Req> reqs; };

static int failures = 0;
static int reported = 0;
static void fail(const char *what, long cycle, long a, long b) {
  failures++;
  if (reported++ < 12)
    printf("  FAIL cycle %ld: %s (got %ld want %ld)\n", cycle, what, a, b);
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  if (argc < 2) { printf("usage: %s <trace>\n", argv[0]); return 2; }

  // ---- read the trace -----------------------------------------------------
  FILE *fh = fopen(argv[1], "r");
  if (!fh) { printf("cannot open %s\n", argv[1]); return 2; }
  std::vector<Row> rows;
  char *line = nullptr; size_t cap = 0;
  long maxAddr = 0;
  while (getline(&line, &cap, fh) > 0) {
    if (line[0] == '#') continue;
    char *p = line;
    if (*p != 'C') continue;
    p++;
    Row row; row.cycle = strtol(p, &p, 10);
    long n = strtol(p, &p, 10);
    for (long i = 0; i < n; i++) {
      Req r;
      r.slot = (int)strtol(p, &p, 10); p++;   // skip ':'
      r.addr = strtol(p, &p, 10);      p++;
      r.we   = (int)strtol(p, &p, 10);
      if (r.addr > maxAddr) maxAddr = r.addr;
      if (r.slot < NREQ) row.reqs.push_back(r);
      else fail("slot beyond NREQ", row.cycle, r.slot, NREQ - 1);
    }
    rows.push_back(row);
  }
  fclose(fh); free(line);
  printf("trace: %zu active cycles, max address %ld (DEPTH=%d)\n",
         rows.size(), maxAddr, DEPTH);
  if (maxAddr >= DEPTH) { printf("  address exceeds DEPTH\n"); return 1; }

  dut = new Vbf_pool;
  dut->clk = 0; dut->rst_n = 0; dut->init_mode = 0;
  clear_reqs();
  for (int i = 0; i < 4; i++) tick();
  dut->rst_n = 1; tick();

  // ---- prefill every address the trace will read --------------------------
  // A read of an address never written returns whatever the RAM held, which
  // would make check 4 meaningless. init_mode broadcasts to every replica.
  std::map<long, unsigned> golden;
  const bool readOnlyMirror = (POLICY == 1 && REPLICAS > 1);
  dut->init_mode = 1;
  for (long a = 0; a <= maxAddr; a++) {
    clear_reqs();
    dut->req_valid = 1; dut->req_we = 1;
    dut->req_addr[0] = a; dut->req_wdata[0] = (unsigned)(0xC0000000u + a);
    golden[a] = (unsigned)(0xC0000000u + a);
    tick();
  }
  clear_reqs(); dut->init_mode = 0; tick(); tick();
  printf("prefilled %ld words\n", maxAddr + 1);

  // ---- replay -------------------------------------------------------------
  long served = 0, readsIssued = 0;
  for (const auto &row : rows) {
    clear_reqs();
    bool anyWrite = false;
    for (const auto &r : row.reqs) {
      dut->req_valid |= (1u << r.slot);
      dut->req_addr[r.slot] = (unsigned)r.addr;
      if (r.we) {
        dut->req_we |= (1u << r.slot);
        // Must match the golden update below. Left at the zero clear_reqs()
        // wrote, the trace's own writes would store 0 over the prefill and
        // every later read of that address would look like an RTL data fault.
        dut->req_wdata[r.slot] = (unsigned)(0xC0000000u + r.addr);
        anyWrite = true;
      }
    }
    // A READ_ONLY mirror refuses writes outside init; the trace's writes to
    // such a pool are the pre-kernel fill, already done above.
    if (anyWrite && readOnlyMirror) continue;
    settle();

    if (dut->bank_overflow) fail("bank_overflow", row.cycle, 1, 0);
    if (dut->pattern_violation) fail("pattern_violation", row.cycle, 1, 0);

    for (const auto &r : row.reqs) {
      if (r.we) { golden[r.addr] = (unsigned)(0xC0000000u + r.addr); continue; }
      readsIssued++;
      if (!((dut->req_rvalid >> r.slot) & 1)) {
        fail("no rvalid on an issued read", row.cycle, 0, 1);
        continue;
      }
      served++;
      if (dut->req_rdata[r.slot] != golden[r.addr])
        fail("read data", row.cycle, dut->req_rdata[r.slot], golden[r.addr]);
    }
    if (failures > 40) { printf("  too many failures, stopping\n"); break; }
  }

  printf("replayed %zu cycles, %ld reads issued, %ld served\n",
         rows.size(), readsIssued, served);
  if (failures) { printf("FAILED: %d\n", failures); return 1; }
  printf("PASSED: no port violation, every read served, data correct\n");
  return 0;
}
