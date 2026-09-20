"""Emit synthesizable RTL and Vivado scripts from a schedule JSON.

This closes the loop the paper's Milestone 4 asks for.  The schedule JSON
already describes the memory topology completely -- pools, banks, replicas,
bank functions, depths, and the BRAM36 tile count the planner *predicted*.
This module turns each of those pools into a standalone synthesizable design
plus a Vivado batch script, so the predicted count can be compared against the
count Vivado actually infers.

That comparison is the check §24.4 is about:

    "BarrierFlow emits memory RTL whose port structure is *explicit*, and then
     checks the synthesized primitive count."

and it is the check the project's founding observation demands, since the whole
motivation was a synthesis tool replicating an array nobody budgeted.

The hand-written RTL library, testbenches and Vivado scripts live *outside*
this Python package, in a sibling ``rtl/`` tree, because they are a
separate deliverable with a separate toolchain: nothing here imports them and
nothing there needs Python at run time.  This module is the bridge -- it reads
a schedule JSON produced by the compiler and writes generated sources into that
tree.  See ``EXPERIMENTS.md`` at the repository root.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BANK_FN_CODE = {"cyclic_mod": 0, "xor_fold": 1, "linear": 0}
POLICY_CODE = {None: 0, "read_only": 1, "broadcast_on_write": 2}
ROUTING_CODE = {"crossbar": 0, "rotate": 1, "stride": 2}

# Hand-written core RTL, in compile order. Paths are relative to the RTL tree
# root, which the generated TCL resolves from its own location -- so the tree
# can be moved or renamed without regenerating anything.
RTL_SOURCES = [
    "rtl/bf_pkg.sv",
    "rtl/bf_barrel_rotate.sv",
    "rtl/bf_tdp_bram.sv",
    "rtl/bf_banked_mem.sv",
    "rtl/bf_pool.sv",
]


def default_rtl_root() -> Path:
    """Locate the sibling ``rtl`` tree.

    Generated sources belong next to the hand-written RTL they instantiate, not
    inside the Python package. Falls back to ``./rtl`` when the
    package has been installed somewhere without its sibling.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "rtl"
        if (candidate / "rtl").is_dir():
            return candidate
    return Path("rtl")


def runs_of(mem: dict[str, Any]) -> int:
    return int(mem.get("runs", 1) or 1)


def strides_of(mem: dict[str, Any]) -> tuple[int, int]:
    """Per-run-window bank-space stride, defaulting to the unit-stride case."""
    st = mem.get("strides") or (1, 1)
    return (int(st[0]), int(st[1]))


def _harness_module(name: str, mem: dict[str, Any], nreq: int) -> str:
    """One synthesizable top per pool.

    Inputs and outputs are registered and narrowed so the pool cannot be
    optimised away or absorbed into I/O, which would make the utilisation
    report meaningless.  Nothing else is in the design, so every inferred
    RAMB primitive belongs to this pool.
    """
    pipe = int(mem.get("pipeline_req", 0) or 0)
    fn = BANK_FN_CODE.get(mem.get("bank_function", "cyclic_mod"), 0)
    pol = POLICY_CODE.get(mem.get("replication_policy"), 0)
    route = ROUTING_CODE.get(mem.get("routing", "crossbar"), 0)
    runs = int(mem.get("runs", 1) or 1)
    deal = 1 if mem.get("deal_static") else 0
    s0, s1 = strides_of(mem)
    banks = int(mem["banks"])
    width = int(mem["word_width"])
    depth = max(1, int(mem["physical_depth"]))
    return f"""
// ---------------------------------------------------------------------------
// Synthesis harness for pool `{mem['pool_id']}`.
//   tensors        : {', '.join(t['name'] for t in mem.get('tensors', [])) or '(none)'}
//   geometry       : {depth} words x {width} b, banks={mem['banks']}, replicas={mem['replicas']}
//   bank function  : {mem.get('bank_function')}
//   policy         : {mem.get('replication_policy')}
//   routing        : {mem.get('routing')} ({runs} run(s), strides {s0}/{s1})
//   bank input reg : {'yes -- read latency 2' if pipe else 'no -- read latency 1'}
//   PREDICTED BRAM36 tiles : {mem.get('bram_tiles')}
//   peak demand    : {mem.get('peak_read', '?')} reads + {mem.get('peak_write', '?')} writes / cycle
// ---------------------------------------------------------------------------
module {name} (
    input  logic clk,
    input  logic rst_n,
    input  logic init_mode,
    input  logic [{nreq - 1}:0] req_valid,
    input  logic [{nreq - 1}:0] req_we,
    input  logic [31:0] addr_seed,
    input  logic [{width - 1}:0] wdata_seed,
    output logic [{width - 1}:0] rdata_xor,
    output logic overflow,
    output logic illegal_write,
    output logic pattern_violation
);
  localparam int PA_W = bf_pkg::bf_aw({depth});

  logic [PA_W-1:0]  addr  [{nreq}];
  logic [{width - 1}:0] wdata [{nreq}];
  logic [{width - 1}:0] rdata [{nreq}];
  logic [{nreq - 1}:0]  rvalid;

  // Registered, mutually-distinct request addresses derived from one seed so
  // the router is exercised but the pin count stays small. Slot i belongs to
  // run window i/BANKS at offset i%BANKS, and is generated at that window's
  // wired stride -- so the addresses a stride-routed pool sees here are the
  // ones it would see in the design.
  //
  // Under static per-source dealing there are 2*REPLICAS windows rather than
  // two -- replica r owns windows 2r and 2r+1 -- and the wired stride follows
  // the window's parity, because every replica is the same module and its two
  // ports carry STRIDE0 and STRIDE1.
  always_ff @(posedge clk) begin
    for (int i = 0; i < {nreq}; i++) begin
      automatic int w = i / {banks};
      automatic int k = i % {banks};
      addr[i]  <= PA_W'(addr_seed + 32'(w) + 32'(k * ((w % 2 == 0) ? {s0} : {s1})));
      wdata[i] <= wdata_seed ^ {width}'(i);
    end
  end

  bf_pool #(
    .WIDTH({width}), .DEPTH({depth}), .BANKS({mem['banks']}),
    .REPLICAS({mem['replicas']}), .BANK_FN({fn}), .POLICY({pol}),
    .ROUTING({route}), .RUNS({runs}), .STRIDE0({s0}), .STRIDE1({s1}),
    .PIPELINE_REQ({pipe}), .DEAL_STATIC({deal}), .NREQ({nreq})
  ) u_pool (
    .clk(clk), .rst_n(rst_n), .init_mode(init_mode),
    .req_valid(req_valid), .req_we(req_we),
    .req_addr(addr), .req_wdata(wdata),
    .req_rdata(rdata), .req_rvalid(rvalid),
    .bank_overflow(overflow), .illegal_write(illegal_write),
    .pattern_violation(pattern_violation)
  );

  // Reduce every read port into one registered output so none is trimmed.
  always_ff @(posedge clk) begin
    automatic logic [{width - 1}:0] acc = '0;
    for (int i = 0; i < {nreq}; i++) acc ^= rdata[i] & {{{width}{{rvalid[i]}}}};
    rdata_xor <= acc;
  end
endmodule
"""


def _pool_row(module: str, pid: str, mem: dict[str, Any], nreq: int,
              pipe: int) -> dict[str, Any]:
    """One manifest row: what the planner predicts for this exact module."""
    return {
        "module": module, "pool_id": pid,
        "word_width": mem["word_width"], "physical_depth": mem["physical_depth"],
        "banks": mem["banks"], "replicas": mem["replicas"],
        "bank_function": mem.get("bank_function"),
        "replication_policy": mem.get("replication_policy"),
        "routing": mem.get("routing", "crossbar"),
        "runs": runs_of(mem),
        "strides": list(strides_of(mem)),
        "deal_static": bool(mem.get("deal_static")),
        "pipeline_req": pipe,
        "read_latency": 1 + pipe,
        "predicted_bram36": mem.get("bram_tiles"),
        "nreq": nreq,
        "tensors": [t["name"] for t in mem.get("tensors", [])],
    }


def emit_pool_harnesses(schedule: dict[str, Any], outdir: Path,
                        min_nreq: int = 2, max_nreq: int = 64,
                        pipeline_variants: bool = True) -> dict[str, Any]:
    """Write one harness module per pool plus a manifest of predictions.

    ``pipeline_variants`` additionally emits a ``_pl`` twin of every pool with a
    register at the bank inputs. Round v5 left the 16-lane pool at 75.9 MHz on a
    path that was 86.6% routing across only 10 logic levels -- the logic is as
    shallow as it gets and what remains is the physical spread of the banks. A
    register there costs one cycle of read latency, and whether it is worth
    paying is a question one synthesis run can answer if both are built.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    design = schedule.get("design", "design")
    parts, manifest = [], []
    for mem in schedule["memories"]:
        pid = mem["pool_id"]
        # Size the request width from the demand the planner proved, clamped to
        # something synthesizable; a pool proven to serve N accesses per cycle
        # must have N request slots or the hardware is not the modelled machine.
        nreq = int(mem.get("peak_requests") or 0)
        nreq = max(min_nreq, min(max_nreq, nreq or min_nreq))
        name = f"bf_h_{design}_{pid}".replace("-", "_")
        variants = [(name, 0)]
        if pipeline_variants:
            variants.append((f"{name}_pl", 1))
        for vname, vpipe in variants:
            parts.append(_harness_module(vname, dict(mem, pipeline_req=vpipe), nreq))
            manifest.append(_pool_row(vname, pid, mem, nreq, vpipe))
    header = ("// GENERATED by barrierflow.backend.rtl_emit -- do not edit.\n"
              f"// design: {design}\n"
              f"// target: {schedule.get('target')}\n"
              "// One module per pool, so the file name matches none of them.\n"
              "/* verilator lint_off DECLFILENAME */\n")
    (outdir / f"bf_harness_{design}.sv").write_text(header + "\n".join(parts), encoding="utf-8")
    return {"design": design, "target": schedule.get("target"), "pools": manifest}


def emit_vivado_tcl(manifest: dict[str, Any], outdir: Path,
                    part: str = "xc7a100tcsg324-1", place: bool | None = None) -> None:
    """Batch script: synthesize each harness alone and report utilisation.

    ``place`` adds place-and-route and a second timing report. It defaults to on
    for designs and off for the calibration sweep, because of what round v4
    showed: post-synthesis timing on an unplaced netlist put **84.6% of the
    critical path in estimated routing**, which makes the absolute number
    untrustworthy in either direction. For a handful of design pools the real
    answer is worth the runtime; for 166 calibration points it is not, and there
    the post-synthesis number is still a valid *relative* comparison across
    configurations.
    """
    design = manifest["design"]
    if place is None:
        place = design != "calibration"
    mods = [p["module"] for p in manifest["pools"]]
    src = "\n".join(f'read_verilog -sv [file join $root {s}]' for s in RTL_SOURCES)
    # Post-synthesis timing leaves every net unplaced, so its delays are wire-load
    # guesses. Placing and routing turns "95 logic levels looks bad" into a number
    # that can be trusted.
    # Wrapped in catch: this is a multi-hour batch run, and one module failing
    # to place must not abort the modules after it. A missing timing_routed.rpt
    # simply falls back to the post-synthesis number in the parser.
    place_block = ("""  if {[catch {
    opt_design
    place_design
    phys_opt_design
    route_design
    report_timing_summary -delay_type max -max_paths 1 -significant_digits 3 \\
      -file [file join $outdir "$m.timing_routed.rpt"]
  } msg]} {
    puts "WARNING: place-and-route failed for $m: $msg"
  }
""" if place else "")
    tcl = f"""# GENERATED by barrierflow.backend.rtl_emit -- do not edit.
# Topology check: synthesize each memory pool on its own and report how many
# block RAM primitives Vivado actually infers, for comparison against the
# count the planner predicted.
set root [file normalize [file join [file dirname [info script]] ..]]
set outdir [file join $root syn reports]
file mkdir $outdir

set mods {{{' '.join(mods)}}}

# Clear this design's old reports first. Module names are stable across
# regenerations but the pools behind them are not, so a stale file would be
# silently matched to a different memory.
foreach m $mods {{
  file delete -force [file join $outdir "$m.util.rpt"]
  file delete -force [file join $outdir "$m.hier.rpt"]
  file delete -force [file join $outdir "$m.timing.rpt"]
  file delete -force [file join $outdir "$m.timing_routed.rpt"]
}}

foreach m $mods {{
  puts "=== synthesizing $m ==="
  create_project -in_memory -part {part}
{src}
  read_verilog -sv [file join $root syn bf_harness_{design}.sv]
  # A clock the pool must actually meet. Without a constraint the timing report
  # is vacuous, and every area number so far has been reported with no evidence
  # the design runs at the 100 MHz the Nexys A7 oscillator provides.
  #
  # Read as XDC rather than called directly: before synth_design the design is
  # not elaborated, so `get_ports clk` would match nothing. read_xdc defers the
  # constraint to elaboration, which also lets it drive synthesis rather than
  # only being reported against afterwards.
  read_xdc [file join $root syn bf_ooc_clock.xdc]
  # out_of_context: no I/O buffers, so the report is the pool and nothing else.
  synth_design -top $m -part {part} -mode out_of_context -flatten_hierarchy none
  report_utilization -file [file join $outdir "$m.util.rpt"]
  report_utilization -hierarchical -file [file join $outdir "$m.hier.rpt"]
  # Post-synthesis WNS: an estimate, not signoff, but it is the difference
  # between "this fits" and "this fits and runs".
  report_timing_summary -delay_type max -max_paths 1 -significant_digits 3 \
    -file [file join $outdir "$m.timing.rpt"]
{place_block}  close_project
}}
puts "=== topology check complete: reports in syn/reports ==="
"""
    (outdir / f"run_topology_check_{design}.tcl").write_text(tcl, encoding="utf-8")
    # One clock constraint shared by every out-of-context pool run. 10 ns is the
    # Nexys A7's 100 MHz oscillator, which is the rate the cycle counts assume.
    (outdir / "bf_ooc_clock.xdc").write_text(
        "# GENERATED by barrierflow.backend.rtl_emit -- do not edit.\n"
        "# Out-of-context clock for the pool topology checks: 100 MHz, the rate\n"
        "# every makespan in the results tables is quoted at.\n"
        "create_clock -period 10.000 -name clk [get_ports clk]\n",
        encoding="utf-8")


def emit_all(schedule_path: str | Path, outdir: str | Path | None = None,
             part: str = "xc7a100tcsg324-1") -> dict[str, Any]:
    """Read a schedule JSON and write harnesses, TCL, and the prediction manifest.

    Args:
        outdir: where the generated sources go. Defaults to ``syn/`` inside the
            sibling RTL tree, beside the hand-written sources they instantiate.
    """
    schedule = json.loads(Path(schedule_path).read_text(encoding="utf-8"))
    outdir = Path(outdir) if outdir is not None else (default_rtl_root() / "syn")
    manifest = emit_pool_harnesses(schedule, outdir)
    emit_vivado_tcl(manifest, outdir, part=part)
    (outdir / f"predictions_{manifest['design']}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ── Calibration sweep ─────────────────────────────────────────────────────

CALIB_BANKS = (1, 2, 4, 8, 16)
CALIB_REPLICAS = (1, 2, 4)
CALIB_NREQ = (2, 4, 8, 16, 32)
CALIB_ROUTING = ("crossbar", "rotate")
# Round v1 fixed depth at 4096 and width at 32, so both are extrapolations in
# the fitted model -- and the held-out design, whose hot pool is 8192 deep, came
# out 39% under. These axes close that gap. They are swept on a reduced
# (banks, replicas, nreq) grid so the point count stays runnable.
CALIB_DEPTHS = (1024, 4096, 16384)
CALIB_WIDTHS = (16, 32, 64)
CALIB_GEOM_GRID = ((4, 1, 8), (16, 1, 16), (16, 2, 32))


def emit_calibration_sweep(outdir: str | Path | None = None,
                           part: str = "xc7a100tcsg324-1",
                           word_width: int = 32, depth: int = 4096,
                           include_geometry: bool = True) -> dict[str, Any]:
    """Emit a sweep that turns the interconnect cost model into a fitted one.

    Round v0 gave three data points and a model good to about +12% in total,
    with the per-pool scale factor ranging over 1.35-1.77. That is a guess with
    error bars, not a calibration, and it now has to carry weight: the fabric
    term decides which designs are buildable, and the rotate-mode term has never
    been measured at all.

    This sweeps (banks, replicas, nreq, routing) at a fixed width and depth so
    each factor can be separated. Combinations that cannot occur are skipped: a
    rotation places at most ``2 * banks`` requests, and replicas only matter
    above one bank.
    """
    outdir = Path(outdir) if outdir is not None else (default_rtl_root() / "syn")
    outdir.mkdir(parents=True, exist_ok=True)

    parts, manifest = [], []
    for routing in CALIB_ROUTING:
        for banks in CALIB_BANKS:
            for replicas in CALIB_REPLICAS:
                for nreq in CALIB_NREQ:
                    if replicas > 1 and banks == 1:
                        continue
                    if routing == "rotate" and nreq > 2 * banks:
                        continue          # a rotation cannot place these
                    if routing == "rotate" and banks == 1:
                        continue          # degenerate, identical to crossbar
                    name = f"bf_cal_{routing}_b{banks}_r{replicas}_n{nreq}"
                    mem = {
                        "pool_id": f"cal_{routing}_b{banks}_r{replicas}_n{nreq}",
                        "word_width": word_width, "physical_depth": depth,
                        "banks": banks, "replicas": replicas,
                        "bank_function": "cyclic_mod",
                        "replication_policy": "read_only" if replicas > 1 else None,
                        "routing": routing,
                        "bram_tiles": None, "tensors": [],
                        "peak_read": nreq, "peak_write": 0, "peak_requests": nreq,
                    }
                    parts.append(_harness_module(name, mem, nreq))
                    manifest.append({
                        "module": name, "pool_id": mem["pool_id"],
                        "word_width": word_width, "physical_depth": depth,
                        "banks": banks, "replicas": replicas, "nreq": nreq,
                        "routing": routing, "bank_function": "cyclic_mod",
                        "replication_policy": mem["replication_policy"],
                        "predicted_bram36": None, "tensors": [],
                    })

    # ---- runs axis ------------------------------------------------------
    # The RTL instantiates one rotation per bank port whatever RUNS is, so a
    # two-run router should cost the same as a one-run one. That is a
    # prediction, and these points are what test it.
    for banks in (4, 8, 16):
        nreq = 2 * banks
        name = f"bf_cal_rotate2_b{banks}_r1_n{nreq}"
        mem = {
            "pool_id": f"cal_rotate2_b{banks}_r1_n{nreq}",
            "word_width": word_width, "physical_depth": depth,
            "banks": banks, "replicas": 1, "bank_function": "cyclic_mod",
            "replication_policy": None, "routing": "rotate", "runs": 2,
            "bram_tiles": None, "tensors": [],
            "peak_read": nreq, "peak_write": 0, "peak_requests": nreq,
        }
        parts.append(_harness_module(name, mem, nreq))
        manifest.append({
            "module": name, "pool_id": mem["pool_id"],
            "word_width": word_width, "physical_depth": depth,
            "banks": banks, "replicas": 1, "nreq": nreq,
            "routing": "rotate", "runs": 2, "bank_function": "cyclic_mod",
            "replication_policy": None, "predicted_bram36": None, "tensors": [],
        })

    # ---- stride axis ----------------------------------------------------
    # The stride router is the rotation network behind a constant permutation,
    # and a constant permutation is wiring. So it should cost *exactly* what
    # the rotation costs at the same geometry. These points pair one-for-one
    # with the rotate grid above so the comparison is direct rather than
    # modelled; a measurable gap would mean the permutation is not free after
    # place-and-route, which is the only way this whole approach fails.
    for banks in (4, 8, 16):
        for stride in (3, 65):
            nreq = banks
            tag = f"b{banks}_r1_n{nreq}_s{stride}"
            name = f"bf_cal_stride_{tag}"
            mem = {
                "pool_id": f"cal_stride_{tag}",
                "word_width": word_width, "physical_depth": depth,
                "banks": banks, "replicas": 1, "bank_function": "cyclic_mod",
                "replication_policy": None, "routing": "stride", "runs": 1,
                "strides": (stride, 1),
                "bram_tiles": None, "tensors": [],
                "peak_read": nreq, "peak_write": 0, "peak_requests": nreq,
            }
            parts.append(_harness_module(name, mem, nreq))
            manifest.append({
                "module": name, "pool_id": mem["pool_id"],
                "word_width": word_width, "physical_depth": depth,
                "banks": banks, "replicas": 1, "nreq": nreq,
                "routing": "stride", "runs": 1, "strides": [stride, 1],
                "bank_function": "cyclic_mod", "replication_policy": None,
                "predicted_bram36": None, "tensors": [],
            })
    # Two windows at different strides: the case a shared tensor read by two
    # operations at unrelated pitches actually produces.
    for banks in (8, 16):
        nreq = 2 * banks
        tag = f"b{banks}_r1_n{nreq}_s3_5"
        name = f"bf_cal_stride2_{tag}"
        mem = {
            "pool_id": f"cal_stride2_{tag}",
            "word_width": word_width, "physical_depth": depth,
            "banks": banks, "replicas": 1, "bank_function": "cyclic_mod",
            "replication_policy": None, "routing": "stride", "runs": 2,
            "strides": (3, 5),
            "bram_tiles": None, "tensors": [],
            "peak_read": nreq, "peak_write": 0, "peak_requests": nreq,
        }
        parts.append(_harness_module(name, mem, nreq))
        manifest.append({
            "module": name, "pool_id": mem["pool_id"],
            "word_width": word_width, "physical_depth": depth,
            "banks": banks, "replicas": 1, "nreq": nreq,
            "routing": "stride", "runs": 2, "strides": [3, 5],
            "bank_function": "cyclic_mod", "replication_policy": None,
            "predicted_bram36": None, "tensors": [],
        })

    # ---- depth and width axes -------------------------------------------
    # Held fixed in v1, so the fitted model extrapolates along both. Swept here
    # on a small (banks, replicas, nreq) grid, for each router.
    if include_geometry:
        for routing in CALIB_ROUTING:
            for (banks, replicas, nreq) in CALIB_GEOM_GRID:
                if routing == "rotate" and nreq > 2 * banks:
                    continue
                for d in CALIB_DEPTHS:
                    for w in CALIB_WIDTHS:
                        if d == depth and w == word_width:
                            continue      # already covered by the main grid
                        name = f"bf_cal_{routing}_b{banks}_r{replicas}_n{nreq}_d{d}_w{w}"
                        mem = {
                            "pool_id": f"cal_{routing}_b{banks}_r{replicas}_n{nreq}_d{d}_w{w}",
                            "word_width": w, "physical_depth": d,
                            "banks": banks, "replicas": replicas,
                            "bank_function": "cyclic_mod",
                            "replication_policy": "read_only" if replicas > 1 else None,
                            "routing": routing, "bram_tiles": None, "tensors": [],
                            "peak_read": nreq, "peak_write": 0, "peak_requests": nreq,
                        }
                        parts.append(_harness_module(name, mem, nreq))
                        manifest.append({
                            "module": name, "pool_id": mem["pool_id"],
                            "word_width": w, "physical_depth": d,
                            "banks": banks, "replicas": replicas, "nreq": nreq,
                            "routing": routing, "bank_function": "cyclic_mod",
                            "replication_policy": mem["replication_policy"],
                            "predicted_bram36": None, "tensors": [],
                        })

    header = ("// GENERATED by barrierflow.backend.rtl_emit -- do not edit.\n"
              "// Interconnect cost calibration sweep.\n"
              f"// {len(manifest)} points.\n"
              "/* verilator lint_off DECLFILENAME */\n")
    (outdir / "bf_harness_calibration.sv").write_text(header + "\n".join(parts), encoding="utf-8")

    man = {"design": "calibration", "target": part, "pools": manifest}
    emit_vivado_tcl(man, outdir, part=part)
    (outdir / "predictions_calibration.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man
