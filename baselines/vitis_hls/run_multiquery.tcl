# ============================================================================
# run_multiquery.tcl -- BarrierFlow HLS baseline, stage 3
#
#   vitis_hls -f run_multiquery.tcl
#
# Same driver as run_linear.tcl, same path handling (cd into the work dir and
# add sources by bare filename, because Vitis HLS relativizes an add_files
# path against the project's PARENT but resolves it against the launch
# directory -- those agree only for a project one level below cwd).
#
# Projects go under ./work_multiquery so stages 1 and 2 are left alone.
#
# Sweeps HEAD COUNTS as well as variants.  The H axis is the point of stage 3:
# linear attention's fork is 2-way, this one is H-way, and how the cost of the
# duplication workaround moves with H is the question.
#
#   Subset by variant:  set MQ_VARIANTS=1 2 10 11
#   Subset by heads:    set MQ_HEADS_LIST=2 4
#   Both:               set MQ_VARIANTS=11 ; set MQ_HEADS_LIST=1 2 3 4
#                       vitis_hls -f run_multiquery.tcl
#
# Default sweep is 14 variants x H in {1,2} = 28 runs.  Expect 60-100 minutes;
# variants 5, 13 and 14 are the slow ones (unrolled), variant 10 fails fast.
# ============================================================================

set part   xc7a100tcsg324-1
if {[info exists ::env(MQ_PART)]} {
    set part [string trim $::env(MQ_PART)]
}
set period 10
set top    multiquery_attention

# Device note.  BarrierFlow's measured point is xc7a100tcsg324-1 (135 BRAM36),
# and on that part this workload only closes at H<=2 -- at H>=3 the planner
# reports INFEASIBLE rather than emitting an illegal design.  To sweep higher
# head counts, target the larger part BOTH sides can hold:
#
#   set MQ_PART=xc7a200tfbg484-1
#   set MQ_HEADS_LIST=2 3 4
#
# Keep the two device sweeps in separate work trees; parse them separately.

set variants {1 2 3 4 5 6 7 8 9 10 11 12 13 14}
if {[info exists ::env(MQ_VARIANTS)]} {
    set variants [split [string trim $::env(MQ_VARIANTS)]]
}

# Default is the xc7a100t-appropriate sweep: H=1 is the control (no shared-read
# fork at all) and H=2 is the smallest fork that forces the duplication.  For
# the larger part use MQ_HEADS_LIST=2 3 4.
set headlist {1 2}
if {[info exists ::env(MQ_HEADS_LIST)]} {
    set headlist [split [string trim $::env(MQ_HEADS_LIST)]]
}

set srcdir [file normalize [file dirname [info script]]]
set tag [string map {"-" "_"} $part]
set outdir [file join $srcdir work_multiquery_$tag]

foreach f {multiquery_attention.cpp multiquery_attention.h} {
    if {![file exists [file join $srcdir $f]]} {
        puts "=== BF MQ FATAL: source not found: [file join $srcdir $f]"
        exit 1
    }
}

file mkdir $outdir
file copy -force [file join $srcdir multiquery_attention.cpp] [file join $outdir multiquery_attention.cpp]
file copy -force [file join $srcdir multiquery_attention.h]   [file join $outdir multiquery_attention.h]
cd $outdir

puts "=== BF MQ cwd     : [pwd]"
puts "=== BF MQ part    : $part"
puts "=== BF MQ period  : $period ns"
puts "=== BF MQ top     : $top"
puts "=== BF MQ heads   : $headlist"
puts "=== BF MQ variants: $variants"

set summary {}

foreach h $headlist {
    foreach v $variants {
        puts ""
        puts "=== BF MQ BEGIN H $h VARIANT $v ==="
        set t0 [clock seconds]
        if {[catch {
            open_project -reset proj_h${h}_v${v}
            set_top $top
            add_files multiquery_attention.cpp \
                -cflags "-DMQ_VARIANT=$v -DMQ_HEADS=$h -std=c++14"
            open_solution -reset -flow_target vivado sol
            set_part $part
            create_clock -period $period -name default
            csynth_design
        } err]} {
            puts "=== BF MQ H $h VARIANT $v FAILED ==="
            puts "=== BF MQ H $h VARIANT $v ERROR: $err"
        }
        catch {close_project}
        set dt [expr {[clock seconds] - $t0}]

        set rpt [file join $outdir proj_h${h}_v${v} sol syn report ${top}_csynth.rpt]
        if {[file exists $rpt]} {
            puts "=== BF MQ END H $h VARIANT $v OK (${dt}s) ==="
            lappend summary "h${h}v${v} OK(${dt}s)"
        } else {
            puts "=== BF MQ END H $h VARIANT $v NO REPORT (${dt}s) ==="
            lappend summary "h${h}v${v} NO-REPORT"
        }
    }
}

puts ""
puts "=== BF MQ SUMMARY: $summary"
puts "=== BF MQ ALL DONE ==="
exit
