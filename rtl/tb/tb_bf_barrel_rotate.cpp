// Exhaustive check that the barrel network implements dout[i] = din[(i+amt)%ROT_N]
// for every rotation amount. If this is wrong the router silently mis-addresses
// memory, so it is checked over the whole amt space rather than sampled.
#include "Vbf_barrel_rotate.h"
#include "verilated.h"
#include <cstdio>
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vbf_barrel_rotate* dut = new Vbf_barrel_rotate;
  int bad = 0;
  for (int amt = 0; amt < ROT_N; amt++) {
    for (int i = 0; i < ROT_N; i++) dut->din[i] = 0x100 + i;
    dut->amt = amt;
    dut->eval();
    for (int i = 0; i < ROT_N; i++) {
      unsigned want = 0x100 + ((i + amt) % ROT_N);
      if (dut->dout[i] != want) {
        if (bad < 4) printf("  MISMATCH amt=%d i=%d: got %u want %u\n",
                            amt, i, (unsigned)dut->dout[i], want);
        bad++;
      }
    }
  }
  printf("  ROT_N=%d: %d rotations x %d elements, %d mismatch(es)\n", ROT_N, ROT_N, ROT_N, bad);
  dut->final(); delete dut;
  return bad ? 1 : 0;
}
