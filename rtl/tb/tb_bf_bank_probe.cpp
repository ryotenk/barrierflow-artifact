// Cross-language equivalence check: SystemVerilog pi_t/h_t versus the Python
// memory_library implementation. Reads a golden file emitted by Python.
#include "Vbf_bank_probe.h"
#include "verilated.h"
#include <cstdio>
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vbf_bank_probe* dut = new Vbf_bank_probe;
  FILE* f = fopen(argv[1], "r");
  if (!f) { printf("cannot open golden file\n"); return 2; }
  int addr, gb, gl, n = 0, bad = 0;
  while (fscanf(f, "%d %d %d", &addr, &gb, &gl) == 3) {
    dut->addr = addr; dut->eval();
    if ((int)dut->bank != gb || (int)dut->local_addr != gl) {
      if (bad < 5)
        printf("  MISMATCH addr=%d: rtl=(%d,%d) python=(%d,%d)\n",
               addr, (int)dut->bank, (int)dut->local_addr, gb, gl);
      bad++;
    }
    n++;
  }
  fclose(f);
  printf("  %d addresses checked, %d mismatch(es)\n", n, bad);
  dut->final(); delete dut;
  return bad ? 1 : 0;
}
