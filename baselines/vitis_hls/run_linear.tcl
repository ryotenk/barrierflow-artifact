# ============================================================================
# run_linear.tcl -- BarrierFlow HLS baseline, stage 2
#
#   vitis_hls -f run_linear.tcl
#
# Same driver as run_probe.tcl, same path handling (cd into the work dir and
# add sources by bare filename, because Vitis HLS relativizes an add_files
# path against the project's PARENT but resolves it against the launch
# directory -- those agree only for a project one level below cwd).
#
# Projects go under ./work_linear so stage 1's ./work is left alone.
#
# Subset:  set LA_VARIANTS=1 2 10 11
#          vitis_hls -f run_linear.tcl
# ============================================================================

set part   xc7a100tcsg324-1
set period 10
set top    linear_attention

set variants {1 2 3 4 5 6 7 8 9 10 11 12 13 14}
if {[info exists ::env(LA_VARIANTS)]} {
    set variants [split [string trim $::env(LA_VARIANTS)]]
}

set srcdir [file normalize [file dirname [info script]]]
set outdir [file join $srcdir work_linear]

foreach f {linear_attention.cpp linear_attention.h} {
    if {![file exists [file join $srcdir $f]]} {
        puts "=== BF LINEAR FATAL: source not found: [file join $srcdir $f]"
        exit 1
    }
}

file mkdir $outdir
file copy -force [file join $srcdir linear_attention.cpp] [file join $outdir linear_attention.cpp]
file copy -force [file join $srcdir linear_attention.h]   [file join $outdir linear_attention.h]
cd $outdir

puts "=== BF LINEAR cwd     : [pwd]"
puts "=== BF LINEAR part    : $part"
puts "=== BF LINEAR period  : $period ns"
puts "=== BF LINEAR top     : $top"
puts "=== BF LINEAR variants: $variants"

set summary {}

foreach v $variants {
    puts ""
    puts "=== BF LINEAR BEGIN VARIANT $v ==="
    set t0 [clock seconds]
    if {[catch {
        open_project -reset proj_v$v
        set_top $top
        add_files linear_attention.cpp -cflags "-DLA_VARIANT=$v -std=c++14"
        open_solution -reset -flow_target vivado sol
        set_part $part
        create_clock -period $period -name default
        csynth_design
    } err]} {
        puts "=== BF LINEAR VARIANT $v FAILED ==="
        puts "=== BF LINEAR VARIANT $v ERROR: $err"
    }
    catch {close_project}
    set dt [expr {[clock seconds] - $t0}]

    set rpt [file join $outdir proj_v$v sol syn report ${top}_csynth.rpt]
    if {[file exists $rpt]} {
        puts "=== BF LINEAR END VARIANT $v OK (${dt}s) ==="
        lappend summary "v$v OK(${dt}s)"
    } else {
        puts "=== BF LINEAR END VARIANT $v NO REPORT (${dt}s) ==="
        lappend summary "v$v NO-REPORT"
    }
}

puts ""
puts "=== BF LINEAR SUMMARY: $summary"
puts "=== BF LINEAR ALL DONE ==="
exit
