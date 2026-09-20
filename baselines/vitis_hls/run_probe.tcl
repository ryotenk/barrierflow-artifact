# ============================================================================
# run_probe.tcl -- BarrierFlow HLS baseline, stage 1
#
#   vitis_hls -f run_probe.tcl
#
# Synthesizes every variant of probe_shared_read.cpp into its own project
# under ./work, so one variant failing (which is itself a result) does not
# take the rest of the run down.
#
# To run a subset:   set env var PROBE_VARIANTS, e.g.
#   set PROBE_VARIANTS=3 4 5
#   vitis_hls -f run_probe.tcl
#
# Path handling, deliberately paranoid: Vitis HLS relativizes an add_files
# path against the project's PARENT directory when it stores it, but resolves
# it against the launch directory when it reads it.  Those two agree only when
# the project directory is an immediate child of the cwd.  So we cd into work/,
# keep a copy of the source there, and add it by bare filename -- no ".."
# anywhere in the stored path.
# ============================================================================

set part   xc7a100tcsg324-1
set period 10

set variants {1 2 3 4 5 6 7 8 9 10 11 12 13 14 15}
if {[info exists ::env(PROBE_VARIANTS)]} {
    set variants [split [string trim $::env(PROBE_VARIANTS)]]
}

set srcdir  [file normalize [file dirname [info script]]]
set srcfile [file join $srcdir probe_shared_read.cpp]
set outdir  [file join $srcdir work]

if {![file exists $srcfile]} {
    puts "=== BF PROBE FATAL: source not found: $srcfile"
    exit 1
}

file mkdir $outdir
file copy -force $srcfile [file join $outdir probe_shared_read.cpp]
cd $outdir

puts "=== BF PROBE srcdir  : $srcdir"
puts "=== BF PROBE cwd     : [pwd]"
puts "=== BF PROBE part    : $part"
puts "=== BF PROBE period  : $period ns"
puts "=== BF PROBE variants: $variants"

set summary {}

foreach v $variants {
    puts ""
    puts "=== BF PROBE BEGIN VARIANT $v ==="
    set ok 1
    if {[catch {
        open_project -reset proj_v$v
        set_top probe
        add_files probe_shared_read.cpp -cflags "-DPROBE_V=$v -std=c++14"
        open_solution -reset -flow_target vivado sol
        set_part $part
        create_clock -period $period -name default
        csynth_design
    } err]} {
        set ok 0
        puts "=== BF PROBE VARIANT $v FAILED ==="
        puts "=== BF PROBE VARIANT $v ERROR: $err"
    }
    catch {close_project}

    # a variant only counts as run if it actually produced a report
    set rpt [file join $outdir proj_v$v sol syn report probe_csynth.rpt]
    if {[file exists $rpt]} {
        puts "=== BF PROBE END VARIANT $v OK (report written) ==="
        lappend summary "v$v OK"
    } else {
        puts "=== BF PROBE END VARIANT $v NO REPORT ==="
        lappend summary "v$v NO-REPORT"
    }
}

puts ""
puts "=== BF PROBE SUMMARY: $summary"
puts "=== BF PROBE ALL DONE ==="
exit
