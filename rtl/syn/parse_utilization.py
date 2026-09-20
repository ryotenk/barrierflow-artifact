#!/usr/bin/env python3
"""Compare Vivado's inferred block RAM count against the planner's prediction.

This is the Milestone-4 check.  The planner costs every pool in 36 Kb tiles
using the geometry rules in models/memory_library.py; Vivado reports what it
actually inferred.  Where the two disagree, the *model* is wrong, and the size
and direction of the disagreement says which rule is wrong.

Vivado reports RAMB36E1 and RAMB18E1 separately.  A RAMB18 is half a tile, so
the comparable figure is  ramb36 + ramb18/2.

Usage:
    python syn/parse_utilization.py syn/predictions_linear.json syn/reports
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def parse_report(path: Path) -> dict[str, float]:
    """Pull primitive counts out of a report_utilization text report."""
    txt = path.read_text(errors="ignore")
    out = {"ramb36": 0.0, "ramb18": 0.0, "lut": 0, "ff": 0, "lutram": 0}
    for line in txt.splitlines():
        if not line.strip().startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 2:
            continue
        name = cols[0]
        num = next((c for c in cols[1:] if re.fullmatch(r"\d+(\.\d+)?", c)), None)
        if num is None:
            continue
        v = float(num)
        low = name.lower()
        if low in ("block ram tile", "block ram tile*"):
            out["ramb36"] = max(out["ramb36"], v)
        elif low.startswith("ramb36") or low == "ramb36e1":
            out["ramb36"] = max(out["ramb36"], v)
        elif low.startswith("ramb18") or low == "ramb18e1":
            out["ramb18"] = max(out["ramb18"], v)
        elif low in ("slice luts", "slice luts*", "clb luts", "clb luts*"):
            out["lut"] = max(out["lut"], int(v))
        elif low in ("slice registers", "register as flip flop", "clb registers"):
            out["ff"] = max(out["ff"], int(v))
        elif "lut as memory" in low:
            out["lutram"] = max(out["lutram"], int(v))
    return out


def parse_timing(path: Path) -> dict[str, float | None]:
    """Worst negative slack and the implied maximum clock, from a timing summary.

    Post-synthesis, so it is an estimate rather than signoff -- but it is the
    difference between "this design fits" and "this design fits and runs", and
    the first three synthesis rounds reported only the former.
    """
    out: dict[str, float | None] = {"wns_ns": None, "fmax_mhz": None}
    if not path.exists():
        return out
    txt = path.read_text(errors="ignore")
    m = re.search(r"^\s*WNS\(ns\).*$", txt, re.M)
    if m:
        # The value line follows the header and its separator.
        tail = txt[m.end():].splitlines()
        for line in tail:
            nums = re.findall(r"-?\d+\.\d+", line)
            if nums:
                out["wns_ns"] = float(nums[0])
                break
    if out["wns_ns"] is None:
        m = re.search(r"slack \(\w+\)\s+(-?\d+\.\d+)", txt)
        if m:
            out["wns_ns"] = float(m.group(1))
    if out["wns_ns"] is not None:
        period = 10.0 - out["wns_ns"]          # the TCL constrains 10 ns
        out["fmax_mhz"] = round(1000.0 / period, 1) if period > 0 else None
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    manifest = json.loads(Path(sys.argv[1]).read_text())
    reports = Path(sys.argv[2])

    # A calibration sweep has no BRAM prediction to compare against -- its
    # whole purpose is to measure the fabric cost -- so the table adapts.
    calibration = all(p.get("predicted_bram36") is None for p in manifest["pools"])

    print(f"design: {manifest['design']}   target: {manifest['target']}")
    if calibration:
        print(f"{'point':<38}{'route':<10}{'B':>3}{'R':>3}{'nreq':>5}{'rn':>3}"
              f"{'stride':>8}{'LUT':>8}{'FF':>7}{'BRAM':>6}")
    else:
        print(f"{'pool':<10}{'geometry':<22}{'B':>3}{'R':>3}  {'predicted':>9}{'inferred':>9}"
              f"{'delta':>7}  {'LUT':>7}{'FF':>7}{'WNS':>7}{'Fmax':>8}")
    print("-" * 92)

    rows, tot_pred, tot_inf, missing = [], 0.0, 0.0, []
    for pool in manifest["pools"]:
        rpt = reports / f"{pool['module']}.util.rpt"
        if not rpt.exists():
            missing.append(pool["module"])
            continue
        u = parse_report(rpt)
        # Prefer the post-route report when the run produced one: post-synthesis
        # timing leaves every net unplaced and its delays are wire-load guesses.
        routed = reports / f"{pool['module']}.timing_routed.rpt"
        t = parse_timing(routed)
        t_synth = parse_timing(reports / f"{pool['module']}.timing.rpt")
        if t["wns_ns"] is None:
            t = t_synth
            t["stage"] = "synth"
        else:
            t["stage"] = "routed"
        t["wns_synth_ns"] = t_synth["wns_ns"]
        inferred = u["ramb36"] + u["ramb18"] / 2.0
        row = {"pool_id": pool["pool_id"],
               "inferred_bram36": inferred,
               "ramb36": u["ramb36"], "ramb18": u["ramb18"],
               "lut": u["lut"], "ff": u["ff"], "lutram": u["lutram"],
               "banks": pool["banks"], "replicas": pool["replicas"],
               "nreq": pool.get("nreq"), "routing": pool.get("routing"),
               "runs": pool.get("runs", 1),
               "strides": pool.get("strides", [1, 1]),
               # Which pools were dealt to replicas by source rather than by
               # bank-hit rank. Without this the archived record cannot say
               # which topology was actually measured.
               "deal_static": bool(pool.get("deal_static")),
               "wns_ns": t["wns_ns"], "fmax_mhz": t["fmax_mhz"],
               "timing_stage": t.get("stage"), "wns_synth_ns": t.get("wns_synth_ns"),
               "word_width": pool["word_width"],
               "physical_depth": pool["physical_depth"],
               "bank_function": pool["bank_function"],
               "replication_policy": pool["replication_policy"]}

        if calibration:
            st = pool.get("strides", [1, 1])
            print(f"{pool['pool_id']:<38}{str(pool.get('routing')):<10}"
                  f"{pool['banks']:>3}{pool['replicas']:>3}{str(pool.get('nreq')):>5}"
                  f"{pool.get('runs', 1):>3}{st[0]:>4}/{st[1]:<3}"
                  f"{u['lut']:>8}{u['ff']:>7}{inferred:>6.1f}")
        else:
            pred = float(pool["predicted_bram36"])
            tot_pred += pred
            tot_inf += inferred
            row["predicted_bram36"] = pred
            row["delta"] = inferred - pred
            geom = f"{pool['physical_depth']}w x{pool['word_width']}b"
            tim = ("" if t["wns_ns"] is None
                   else f"{t['wns_ns']:>+7.2f}{t['fmax_mhz']:>8.0f}")
            print(f"{pool['pool_id']:<10}{geom:<22}{pool['banks']:>3}{pool['replicas']:>3}  "
                  f"{pred:>9.0f}{inferred:>9.1f}{inferred - pred:>+7.1f}  "
                  f"{u['lut']:>7}{u['ff']:>7}{tim}")
        rows.append(row)

    if missing:
        print(f"\n!! no report found for {len(missing)} module(s): "
              f"{', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
    slacks = [r["wns_ns"] for r in rows if r.get("wns_ns") is not None]
    if slacks:
        worst = min(slacks)
        stages = {r.get("timing_stage") for r in rows if r.get("wns_ns") is not None}
        stage = "post-route" if stages == {"routed"} else "/".join(sorted(s or "?" for s in stages))
        print(f"\nworst negative slack across {len(slacks)} pool(s): {worst:+.3f} ns "
              f"on a 10 ns constraint -> {1000.0 / (10.0 - worst):.0f} MHz  [{stage}]"
              + ("   *** DOES NOT MEET 100 MHz ***" if worst < 0 else "   (meets 100 MHz)"))
        if stage != "post-route":
            print("  note: post-synthesis nets are unplaced, so their route delays are "
                  "wire-load estimates -- treat the magnitude as indicative only.")
    if rows and not calibration:
        print("-" * 82)
        print(f"{'TOTAL':<38}  {tot_pred:>9.0f}{tot_inf:>9.1f}{tot_inf - tot_pred:>+7.1f}")
        exact = sum(1 for r in rows if abs(r.get("delta", 1)) < 0.01)
        if tot_pred:
            print(f"\n{exact}/{len(rows)} pools match exactly; "
                  f"total error {tot_inf - tot_pred:+.1f} tiles "
                  f"({100.0 * (tot_inf - tot_pred) / tot_pred:+.1f}%)")
    elif rows:
        print("-" * 82)
        by_mode = {m: sum(1 for r in rows if r["routing"] == m)
                   for m in ("crossbar", "rotate", "stride")}
        print(f"{len(rows)} calibration points measured "
              + ", ".join(f"{n} {m}" for m, n in by_mode.items() if n))

    out = Path(sys.argv[1]).with_name(f"topology_check_{manifest['design']}.json")
    out.write_text(json.dumps({"design": manifest["design"], "target": manifest["target"],
                               "pools": rows, "total_predicted": tot_pred,
                               "total_inferred": tot_inf}, indent=2))
    print(f"\nwrote {out}  <-- send this file back")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
