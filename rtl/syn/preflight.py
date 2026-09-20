#!/usr/bin/env python3
"""Check the generated synthesis inputs before spending hours in Vivado.

Every failure this catches is a wasted Vivado run. Checks, per design:

  * every file the TCL reads exists
  * every module the TCL synthesizes is actually in the harness it reads
  * the harness's instantiated parameters match the prediction manifest, so the
    parser is comparing like with like
  * every harness has the `clk` port the out-of-context XDC constrains
  * TCL braces balance
  * the prediction manifest is self-consistent (structured routing needs enough
    request slots for its run windows; strides are odd; nreq is sane)

Usage:  python syn/preflight.py [design ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SYN = Path(__file__).resolve().parent
ROOT = SYN.parent

problems: list[str] = []
notes: list[str] = []


def bad(msg: str) -> None:
    problems.append(msg)


def check_design(design: str) -> None:
    pred = SYN / f"predictions_{design}.json"
    tcl = SYN / f"run_topology_check_{design}.tcl"
    harness = SYN / f"bf_harness_{design}.sv"
    for f in (pred, tcl, harness):
        if not f.exists():
            bad(f"{design}: missing {f.name}")
            return

    man = json.loads(pred.read_text())
    text = tcl.read_text()
    hv = harness.read_text()

    if text.count("{") != text.count("}"):
        bad(f"{design}: unbalanced braces in {tcl.name}")

    # Files the TCL reads must exist.
    for rel in re.findall(r"\[file join \$root ([^\]]+)\]", text):
        parts = rel.split()
        if parts[:2] == ["syn", "reports"]:
            continue                      # created by the script, not read
        if parts and parts[0] in ("syn", "rtl", "tb"):
            p = ROOT.joinpath(*parts)
            if not p.exists() and '"' not in rel:
                bad(f"{design}: {tcl.name} reads missing file {rel}")

    # Modules the TCL synthesizes must exist in the harness.
    mods = re.search(r"set mods \{([^}]*)\}", text)
    tcl_mods = mods.group(1).split() if mods else []
    file_mods = set(re.findall(r"^module (\w+)", hv, re.M))
    for m in tcl_mods:
        if m not in file_mods:
            bad(f"{design}: TCL synthesizes {m}, absent from {harness.name}")
    if set(p["module"] for p in man["pools"]) != set(tcl_mods):
        bad(f"{design}: prediction manifest and TCL disagree on the module list")

    # The out-of-context clock constraint needs a port to attach to.
    for m in tcl_mods:
        body = hv.split(f"module {m}")[1].split("endmodule")[0] if f"module {m}" in hv else ""
        if "clk" not in body:
            bad(f"{design}: {m} has no clk port for bf_ooc_clock.xdc")

    # Harness parameters must match the manifest the parser compares against.
    for pool in man["pools"]:
        m = pool["module"]
        if f"module {m}" not in hv:
            continue
        body = hv.split(f"module {m}")[1].split("endmodule")[0]
        for key, param, default in (("banks", "BANKS", None),
                                    ("replicas", "REPLICAS", None),
                                    ("word_width", "WIDTH", None),
                                    ("physical_depth", "DEPTH", None),
                                    ("nreq", "NREQ", None), ("runs", "RUNS", 1)):
            if key not in pool and default is None:
                bad(f"{design}/{m}: manifest has no '{key}'")
                continue
            want = int(pool.get(key, default))
            hit = re.search(rf"\.{param}\((\d+)\)", body)
            if hit and int(hit.group(1)) != want:
                bad(f"{design}/{m}: harness {param}={hit.group(1)} but manifest "
                    f"{key}={want}")

        # Structured routing lays run windows out at fixed slot offsets.
        if pool["routing"] != "crossbar" and pool.get("runs", 1) > 1:
            if pool["nreq"] <= pool["banks"]:
                bad(f"{design}/{m}: {pool['runs']} run windows but nreq="
                    f"{pool['nreq']} <= banks={pool['banks']}; the second run's "
                    f"slots do not exist")
        for st in pool.get("strides", [1, 1]):
            if pool["routing"] == "stride" and st % 2 == 0:
                bad(f"{design}/{m}: even stride {st} is not invertible mod a "
                    f"power-of-two bank count")
        # Slots a structured router actually provides. One memory offers two
        # run windows; under static per-source dealing each replica gets its
        # own pair, so the rectangle is REPLICAS wide. Getting this wrong is
        # how round v3 shipped a pool that silently dropped six of its eight
        # requests, so the bound is spelled out rather than assumed.
        deal_static = bool(pool.get("deal_static"))
        reps = int(pool.get("replicas", 1) or 1)
        limit = 2 * pool["banks"] * (reps if deal_static else 1)
        if pool["nreq"] > limit and pool["routing"] != "crossbar":
            bad(f"{design}/{m}: nreq={pool['nreq']} exceeds the {limit} slots "
                f"this router provides (2 windows x {pool['banks']} banks"
                + (f" x {reps} replicas" if deal_static else "") + ")")
        if deal_static:
            if pool["routing"] == "crossbar":
                bad(f"{design}/{m}: deal_static with crossbar routing; static "
                    f"dealing exists to avoid the crossbar")
            if reps < 2:
                bad(f"{design}/{m}: deal_static with replicas={reps}; there is "
                    f"nothing to deal across")
            if pool["nreq"] % pool["banks"] != 0:
                bad(f"{design}/{m}: deal_static needs nreq={pool['nreq']} to be "
                    f"a whole number of {pool['banks']}-slot windows")

    routed = "route_design" in text
    notes.append(f"{design:<12} {len(tcl_mods):>3} modules   "
                 f"{'place+route' if routed else 'synth only':<12} "
                 f"{'timing' if 'report_timing_summary' in text else 'NO TIMING':<9}"
                 f"{'xdc' if 'read_xdc' in text else 'NO XDC'}")


def check_sim_configs() -> None:
    """Every word inside run_sim.tcl's config list must be part of a config.

    `#` does not start a comment inside a braced Tcl list -- the braces make it
    a literal, so a "comment" line becomes a run of bare words that `lassign`
    shreds into configurations like `d#_b_r_n_...`. That is not a syntax error
    anywhere; it just silently runs dozens of nonsense simulations and reports
    them all as failures. Prose belongs above the `set configs` line.
    """
    tcl = SYN / "run_sim.tcl"
    if not tcl.exists():
        bad("missing syn/run_sim.tcl")
        return
    text = tcl.read_text()
    try:
        start = text.index("set configs {") + len("set configs {")
        end = text.index("\n}", start)
    except ValueError:
        bad("run_sim.tcl: could not find the `set configs { ... }` block")
        return

    body = text[start:end]
    stray = [w for w in body.split() if not re.fullmatch(r"[{}0-9]+", w)]
    if stray:
        bad(f"run_sim.tcl: {len(stray)} word(s) inside the config list are not "
            f"numbers or braces -- e.g. {stray[:3]}. Tcl does not comment "
            f"inside braces; move prose above `set configs`")

    widths = {len(c.split()) for c in re.findall(r"\{([0-9 ]+)\}", body)}
    if len(widths) > 1:
        bad(f"run_sim.tcl: configurations have differing field counts {sorted(widths)}; "
            f"lassign would silently leave the short ones' trailing fields empty")


def check_declare_before_use() -> None:
    """Module-level nets must be declared before they are read.

    IEEE 1800 gives no forward reference for a module-scope net, but Verilator
    accepts the wrong order silently -- even under -Wall -- while Vivado's VRFC
    rejects it outright. That divergence cost a whole xsim sweep: `write_cycle`
    in bf_pool.sv was declared beside the logic that consumed it and read by an
    earlier block, and every one of 33 configurations failed to elaborate.

    Crude on purpose: strip comments and strings, find module-scope
    declarations, and flag any that a lower line number already mentions.
    """
    decl = re.compile(r"^  (?:logic|wire|reg)\s*(?:\[[^\]]*\]\s*)*([A-Za-z_]\w*)")
    for path in sorted((ROOT / "rtl").glob("*.sv")):
        src = path.read_text().splitlines()
        # Blank out comments so a name mentioned in prose is not a "use".
        code, in_block = [], False
        for line in src:
            if in_block:
                code.append("")
                if "*/" in line:
                    in_block = False
                continue
            if "/*" in line and "*/" not in line:
                in_block = True
                code.append(line.split("/*")[0])
                continue
            code.append(re.sub(r"//.*$", "", line))

        # Where the port list ends; ports are declared in the header and may be
        # referenced anywhere below it.
        body = 0
        for n, line in enumerate(code):
            if re.match(r"^\) \(", line) or re.match(r"^\);", line):
                body = n
                break

        for n, line in enumerate(code):
            if n <= body:
                continue
            m = decl.match(line)
            if not m:
                continue
            name = m.group(1)
            word = re.compile(rf"\b{re.escape(name)}\b")
            for k in range(body + 1, n):
                if word.search(code[k]):
                    bad(f"{path.name}: '{name}' is read on line {k + 1} but not "
                        f"declared until line {n + 1}; Vivado's VRFC rejects "
                        f"this even though Verilator does not")
                    break


def main() -> int:
    designs = sys.argv[1:] or sorted(
        p.stem.replace("predictions_", "") for p in SYN.glob("predictions_*.json"))
    check_declare_before_use()
    check_sim_configs()
    if not (SYN / "bf_ooc_clock.xdc").exists():
        bad("missing syn/bf_ooc_clock.xdc -- the timing reports would be vacuous")
    for d in designs:
        check_design(d)

    print("\n".join(notes))
    print()
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("preflight OK -- nothing here will waste a Vivado run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
