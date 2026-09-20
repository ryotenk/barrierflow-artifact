# ---------------------------------------------------------------------------
# Phase 1: behavioural simulation of the memory pools in Vivado xsim.
#
# Runs tb_bf_pool_sv over every topology the planner emits, and reports
# PASSED/FAILED per configuration.  Run from the package root:
#
#     vivado -mode batch -source syn/run_sim.tcl
#
# Each configuration is (DEPTH BANKS REPLICAS NREQ BANK_FN POLICY) where
# BANK_FN 0=cyclic_mod 1=xor_fold and POLICY 0=none 1=read_only 2=broadcast.
# ---------------------------------------------------------------------------
set root [file normalize [file join [file dirname [info script]] ..]]
set work [file join $root syn xsim_work]
file mkdir $work
cd $work

# DEPTH BANKS REPLICAS NREQ BANK_FN POLICY ROUTING RUNS STRIDE0 STRIDE1 PIPE
#   BANK_FN 0=cyclic_mod 1=xor_fold
#   POLICY  0=none 1=read_only 2=broadcast
#   ROUTING 0=crossbar 1=rotate 2=stride
# Covers every topology in the generated designs, all three routers, and the
# degenerate unbanked case.
# NOTE: `#` is NOT a comment inside a braced Tcl list -- every word in here is
# a list element, so a "comment" line becomes several bogus configurations that
# lassign happily shreds into garbage tags. Keep prose outside the braces.
#
# The last six entries are static per-source dealing (ds=1): the pool synth4br
# could not route, having more co-active sources than one memory has run
# windows. Dealt by source, each replica sees whole lane vectors and rotates.
set configs {
  {64    1  1  2 0 0 0 1 1 1 0 0}
  {64    1  4  8 0 1 0 1 1 1 0 0}
  {64    1  2  4 0 2 0 1 1 1 0 0}
  {64    2  1  4 0 0 0 1 1 1 0 0}
  {64    4  1  8 0 0 0 1 1 1 0 0}
  {64    4  1  4 1 0 0 1 1 1 0 0}
  {64    8  1  8 1 0 0 1 1 1 0 0}
  {64    4  2  8 0 2 0 1 1 1 0 0}
  {64    8  2  8 1 2 0 1 1 1 0 0}
  {64    4  4  8 1 1 0 1 1 1 0 0}
  {128  16  1  8 0 0 0 1 1 1 0 0}
  {128  16  2  8 0 2 0 1 1 1 0 0}
  {128  16  4  8 1 1 0 1 1 1 0 0}
  {64    4  1  8 0 0 1 1 1 1 0 0}
  {64    8  1  8 0 0 1 1 1 1 0 0}
  {64   16  1 16 0 0 1 1 1 1 0 0}
  {128  16  1 32 0 0 1 2 1 1 0 0}
  {64    4  2  8 0 2 1 1 1 1 0 0}
  {512   8  1  8 0 0 2 1 1 1 0 0}
  {512   8  1  8 0 0 2 1 3 1 0 0}
  {1024 16  1 16 0 0 2 1 3 1 0 0}
  {4096 16  1 16 0 0 2 1 65 1 0 0}
  {2048  8  1 16 0 0 2 2 3 5 0 0}
  {2048  8  2 16 1 2 2 1 3 1 0 0}
  {1024 16  1 32 0 0 1 2 1 1 1 0}
  {1024  8  1 16 0 0 0 1 1 1 1 0}
  {1024 16  1 16 0 0 2 1 3 1 1 0}
  {512   4  2 16 0 1 1 2 1 1 0 1}
  {512   4  2 16 0 2 1 2 1 1 0 1}
  {1024  8  2 32 0 1 1 2 1 1 0 1}
  {512   4  4 32 0 1 1 2 1 1 0 1}
  {1024  8  2 32 0 1 2 2 3 1 0 1}
  {512   4  2 16 0 1 1 2 1 1 1 1}
}

set srcs [list \
  [file join $root rtl bf_pkg.sv] \
  [file join $root rtl bf_barrel_rotate.sv] \
  [file join $root rtl bf_tdp_bram.sv] \
  [file join $root rtl bf_banked_mem.sv] \
  [file join $root rtl bf_pool.sv] \
  [file join $root tb  tb_bf_pool_sv.sv]]

set pass 0
set fail 0
set summary {}

foreach cfg $configs {
  lassign $cfg d b r n fn pol rt runs s0 s1 pipe ds
  set tag "d${d}_b${b}_r${r}_n${n}_f${fn}_p${pol}_g${rt}_u${runs}_s${s0}-${s1}_pl${pipe}_ds${ds}"
  puts "=== simulating $tag ==="

  if {[catch {exec xvlog -sv -L work {*}$srcs} msg]} { puts $msg }
  set gens "-generic_top DEPTH=$d -generic_top BANKS=$b -generic_top REPLICAS=$r \
            -generic_top NREQ=$n -generic_top BANK_FN=$fn -generic_top POLICY=$pol \
            -generic_top ROUTING=$rt -generic_top RUNS=$runs \
            -generic_top STRIDE0=$s0 -generic_top STRIDE1=$s1 \
            -generic_top PIPELINE_REQ=$pipe -generic_top DEAL_STATIC=$ds"
  if {[catch {exec xelab -debug off -O2 {*}$gens tb_bf_pool_sv -s sim_$tag} msg]} { puts $msg }
  set out ""
  catch {set out [exec xsim sim_$tag -runall]} out

  if {[string match "*PASSED*" $out]} {
    incr pass; lappend summary "PASS  $tag"
  } else {
    incr fail; lappend summary "FAIL  $tag"
    puts $out
  }
}

set reportdir [file join $root syn reports]
file mkdir $reportdir
set fh [open [file join $reportdir sim_summary.txt] w]

puts "\n================ SIMULATION SUMMARY ================"
puts $fh "BarrierFlow pool simulation summary"
foreach s $summary {
  puts "  $s"
  puts $fh $s
}
puts "  $pass passed, $fail failed"
puts $fh "$pass passed, $fail failed"
close $fh
puts "wrote [file join $reportdir sim_summary.txt]  <-- send this file back"
puts "===================================================="
if {$fail > 0} { exit 1 }
