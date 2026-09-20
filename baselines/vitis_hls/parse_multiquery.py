#!/usr/bin/env python3
"""
parse_multiquery.py -- BarrierFlow HLS baseline, stage 3

Reuses stage 1's report parsers (parse_probe.py) and stage 2's comparison
discipline (parse_linear.py), and adds the axis stage 3 exists for: HEAD COUNT.

Per HLS_BASELINE.md section 4, only BRAM and port-legality are comparable
against BarrierFlow.  LUT and DSP are printed because they are needed to spot
memory migrating out of BRAM into LUTRAM -- NOT as a comparison, since
BarrierFlow's figures cover the memory system only and model the compute
engines rather than synthesizing them.

The BarrierFlow reference numbers are read from mq_bf_reference.json rather
than hardcoded, so this script needs no Python core and no solver.

Usage:  python parse_multiquery.py            (from baselines/vitis_hls/)
        python parse_multiquery.py --work work_multiquery
"""

import argparse
import json
import os
import sys

import parse_probe as pp   # stage 1 harness, reused

TOP = "multiquery_attention"

VARIANTS = {
    1:  "A0  monolithic, local copies, NO pragmas",
    2:  "A1  monolithic, local copies, pipeline",
    3:  "A2  + array_partition cyclic factor=4 dim=2",
    4:  "A3  + array_partition complete dim=2 (Xilinx idiom)",
    5:  "A4  + complete dim=2 + unroll 8",
    6:  "A5  kv/ksum and num/den fused by hand, pipeline",
    7:  "A6  fused + complete dim=2",
    8:  "B1  inputs as interfaces, pipeline",
    9:  "B2  inputs as interfaces + complete dim=2",
    10: "C1  DATAFLOW, SV and sK shared by all H  <-- expect 200-779",
    11: "C2  DATAFLOW, SV and sK duplicated H ways  <-- headline",
    12: "D1  flat pool layout, pipeline",
    13: "A7  16 LANES: tailored cyclic-16 + unroll 16",
    14: "C3  16 LANES + dataflow + H-way duplication  <-- head-to-head",
}

# Variants that copy the inputs into internal arrays, so their measured word
# count covers the same tensors BarrierFlow pools.  STRUCT 2 (v8, v9) leaves
# the inputs outside as interfaces and is not footprint-comparable.
STRUCT1_VARIANTS = (1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14)

# Variants whose point is a REFUSAL, not a number.  A missing report for these
# is the expected result and is reported as such rather than as a failure.
REFUSAL_EXPECTED = (10,)

HERE = os.path.dirname(os.path.abspath(__file__))
REF_PATH = os.path.join(HERE, "mq_bf_reference.json")

# xc7a100tcsg324-1, pinned by run_multiquery.tcl.  Used only when a csynth
# report omits its own Available row -- some do, and treating "unknown" as
# "over the device" would manufacture the result this file exists to measure.
PART_BRAM18, PART_LUT, PART_BRAM36 = 270, 63400, 135


def load_reference():
    if not os.path.exists(REF_PATH):
        print("WARNING: {} not found -- BarrierFlow rows will be omitted."
              .format(os.path.basename(REF_PATH)), file=sys.stderr)
        return {}
    with open(REF_PATH) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.get("heads", {}).items()}


def summarize(rep):
    """Identical to parse_linear.summarize -- kept local so the two stages can
    diverge without one silently changing the other."""
    if not rep:
        return None
    u = rep.get("util", {}) or {}
    av = rep.get("avail", {}) or {}
    mt = rep.get("memory_total") or {}
    try:
        words = int(mt.get("words", 0))
    except (TypeError, ValueError):
        words = 0
    b18 = u.get("bram_18k")
    return {
        "bram_18k": b18,
        "bram36": None if b18 is None else (b18 + 1) // 2,
        "banks": mt.get("banks", "-"),
        "words": words,
        "lut": u.get("lut"),
        "ff": u.get("ff"),
        "dsp": u.get("dsp", u.get("dsp48e")),
        "latency": rep.get("latency_max"),
        "clk_ns": rep.get("clk_estimated_ns"),
        "n_memories": len(rep.get("memories") or []),
        "avail_bram_18k": av.get("bram_18k"),
        "avail_lut": av.get("lut"),
        "avail_from_report": bool(av.get("bram_18k") and av.get("lut")),
        "pct_bram": (None if b18 is None
                     else round(100.0 * b18 / (av.get("bram_18k") or PART_BRAM18))),
        "pct_lut": (None if u.get("lut") is None
                    else round(100.0 * u["lut"] / (av.get("lut") or PART_LUT))),
        "fits": (None if (b18 is None or u.get("lut") is None)
                 else (b18 <= (av.get("bram_18k") or PART_BRAM18)
                       and u["lut"] <= (av.get("lut") or PART_LUT))),
        "mem_time": (None if not (b18 and rep.get("latency_max"))
                     else ((b18 + 1) // 2) * rep["latency_max"]),
    }


FLAGS = ("200-779", "200-885", "204-69", "II Violation", "200-880", "203-712")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=None,
                    help="project tree; default: auto-detect work_multiquery*")
    ap.add_argument("--json", default="multiquery_results.json")
    ap.add_argument("--md", default="multiquery_results.md")
    args = ap.parse_args()

    if args.work is None:
        cands = sorted(d for d in os.listdir(HERE)
                       if d.startswith("work_multiquery") and os.path.isdir(os.path.join(HERE, d)))
        if len(cands) > 1:
            print("several project trees found -- pick one with --work:", file=sys.stderr)
            for c in cands:
                print("   " + c, file=sys.stderr)
            return 2
        args.work = os.path.join(HERE, cands[0]) if cands else "work_multiquery"

    BF = load_reference()

    # ---------------- collect ----------------
    results = {}          # results[h][v]
    for entry in sorted(os.listdir(args.work)) if os.path.isdir(args.work) else []:
        if not entry.startswith("proj_h"):
            continue
        try:
            hpart, vpart = entry[len("proj_h"):].split("_v")
            h, v = int(hpart), int(vpart)
        except ValueError:
            continue
        pdir = os.path.join(args.work, entry, "sol")
        if not os.path.isdir(pdir):
            continue
        rep = pp.parse_variant(pdir, TOP)
        results.setdefault(h, {})[v] = {
            "description": VARIANTS.get(v, "v%d" % v),
            "report_found": rep is not None,
            "summary": summarize(rep),
            "report": rep,
            "messages": pp.parse_log(pdir),
        }

    if not results:
        print("no projects under {} -- run run_multiquery.tcl first".format(args.work))
        return 1

    # ---------------- console ----------------
    # The work tree is named work_multiquery_<part>, so the part comes from it
    # rather than being hardcoded -- a 200t sweep must not be labelled 100t.
    base = os.path.basename(os.path.normpath(args.work))
    part_label = (base[len("work_multiquery_"):].replace("_", "-")
                  if base.startswith("work_multiquery_") and len(base) > len("work_multiquery_")
                  else "part unknown")
    hdr = "{:<4} {:<46} {:>7} {:>6} {:>5} {:>9} {:>7} {:>5} {:>6} {:>9}"
    for h in sorted(results):
        print("=" * 112)
        print("BarrierFlow HLS baseline, stage 3 -- multi-query attention, H={} heads"
              .format(h))
        print("N=64 Df=Dv=32 ap_fixed<32,16> {} @10ns   "
              "({} heads all read the same SV and sK)".format(part_label, h))
        print("=" * 112)
        print(hdr.format("v", "variant", "BRAM18", "BRAM36", "%dev",
                         "latency", "LUT*", "%LUT", "fits?", "BRAM36xcy"))
        print("-" * 112)
        for v in sorted(results[h]):
            s = results[h][v]["summary"]
            desc = VARIANTS.get(v, "v%d" % v)[:46]
            if not s:
                note = "REFUSED" if v in REFUSAL_EXPECTED else "NO REPORT"
                print(hdr.format("v%d" % v, desc, "-", "-", "-", note,
                                 "-", "-", "-", "-"))
            else:
                print(hdr.format(
                    "v%d" % v, desc,
                    s["bram_18k"] if s["bram_18k"] is not None else "-",
                    s["bram36"] if s["bram36"] is not None else "-",
                    "{}%".format(s["pct_bram"]) if s["pct_bram"] is not None else "-",
                    s["latency"] if s["latency"] is not None else "-",
                    s["lut"] if s["lut"] is not None else "-",
                    "{}%".format(s["pct_lut"]) if s["pct_lut"] is not None else "-",
                    {True: "yes", False: "NO", None: "-"}[s["fits"]],
                    "{:.1f}M".format(s["mem_time"] / 1e6) if s["mem_time"] else "-"))
            for m in results[h][v]["messages"]:
                if any(k in m for k in FLAGS):
                    print("      ! " + m[:150])
        bf = BF.get(h)
        if bf:
            print("-" * 112)
            b36, b18 = bf.get("bram36"), bf.get("bram18_equiv")
            mk, lu = bf.get("makespan_cycles"), bf.get("lut")
            print(hdr.format(
                "BF", "BarrierFlow ({}, memory only)".format(
                    bf.get("provenance", "?"))[:46],
                b18 if b18 is not None else "-",
                b36 if b36 is not None else "-",
                "{}%".format(round(100.0 * b18 / 270)) if b18 else "-",
                mk if mk is not None else "-",
                lu if lu is not None else "-",
                "{}%".format(round(100.0 * lu / 63400)) if lu else "-", "yes",
                "{:.1f}M".format(b36 * mk / 1e6) if (b36 and mk) else "-"))
        print("=" * 112)
        print()

    # ---------------- the H axis: what stage 3 exists to show ----------------
    print("=" * 112)
    print("THE H AXIS -- how the cost of the duplication workaround scales")
    print("=" * 112)
    ax = "{:<46} " + " ".join(["{:>12}"] * len(sorted(results)))
    hs = sorted(results)
    print(ax.format("variant", *["H={}".format(h) for h in hs]))
    print("-" * 112)
    for v in sorted(VARIANTS):
        cells = []
        for h in hs:
            s = (results.get(h, {}).get(v) or {}).get("summary")
            if not s:
                cells.append("REFUSED" if v in REFUSAL_EXPECTED else "-")
            else:
                mark = {True: "", False: " X", None: " ?"}[s["fits"]]
                cells.append("{} BRAM36{}".format(s["bram36"], mark))
        if any(c != "-" for c in cells):
            print(ax.format(VARIANTS[v][:46], *cells))
    if BF:
        print("-" * 112)
        cells = []
        for h in hs:
            bf = BF.get(h)
            cells.append("{} BRAM36".format(bf["bram36"])
                         if bf and bf.get("bram36") is not None else "-")
        print(ax.format("BarrierFlow", *cells))
    print("=" * 112)
    print("X = exceeds the device (135 BRAM36 / 63,400 LUT); ? = the report carried no")
    print("    Available row and the pinned part's limits were used instead.  A design")
    print("    over 100% was never placed or routed, so its figures are csynth estimates")
    print("    for something that does not exist -- decisive about fit, nothing more.")
    print()
    print("The question this table answers: v11/v14 duplicate SV and sK once per head,")
    print("which is what HIDA's EliminateMultiConsumer and Stream-HLS's")
    print("SingleStoreMultipleLoads both do automatically and unpriced.  If their BRAM")
    print("grows with H while BarrierFlow's does not, the source-level finding in")
    print("baselines/hida/ and baselines/stream_hls/ has a measured consequence.")
    print()
    print("* LUT is NOT comparable (HLS_BASELINE.md s4): BarrierFlow's figure is the")
    print("  memory system only, with compute engines modelled rather than synthesized.")
    print("  It is shown to catch arrays migrating out of BRAM into LUTRAM -- a variant")
    print("  with low BRAM and a large LUT jump has not saved memory.")
    print("  BarrierFlow's latency is a MODEL figure and its F_max an OOC floor.")
    print("  BRAM and port-legality are the comparable columns.")

    # ---------------- json, FIRST ----------------
    # The JSON is the data; the markdown is a rendering of it.  Write the data
    # before attempting any formatting, so a bug in the latter cannot destroy a
    # run that has already cost an hour of synthesis.  (It did once: a reference
    # key renamed on one side and not the other threw KeyError after every table
    # had already printed, and the run produced no files at all.)
    with open(args.json, "w") as f:
        json.dump({"heads": hs, "results": results, "barrierflow": BF}, f, indent=2)
    print("\nwrote {}".format(args.json))

    # ---------------- markdown ----------------
    try:
        return _write_markdown(args, results, hs, BF)
    except Exception as exc:                      # never lose a synthesis run
        import traceback
        print("\nWARNING: the markdown render failed ({}: {}).".format(
            type(exc).__name__, exc), file=sys.stderr)
        print("The JSON above is complete -- only the .md is missing.",
              file=sys.stderr)
        traceback.print_exc()
        return 0


def _write_markdown(args, results, hs, BF):
    L = ["# Stage-3 results -- multi-query attention vs Vitis HLS\n",
         "N=64, Df=Dv=32, `ap_fixed<32,16>`, `xc7a100tcsg324-1`, 10 ns target.\n",
         "Head counts swept: {}.  All H heads read the same `SV` and `sK` -- "
         "an H-way fork, where stage 2's linear attention had a 2-way one.\n"
         .format(", ".join("H={}".format(h) for h in hs)),
         "Only **BRAM** and **port-legality** are comparable against BarrierFlow "
         "(HLS_BASELINE.md s4). LUT/DSP are listed to detect BRAM->LUTRAM "
         "migration, not as a comparison.\n"]

    for h in hs:
        L.append("\n## H = {}\n".format(h))
        L.append("| v | variant | BRAM18 | BRAM36 | banks | words | latency | "
                 "II notes | LUT* | DSP* |")
        L.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
        for v in sorted(results[h]):
            r = results[h][v]
            s = r["summary"]
            notes = []
            for m in r["messages"]:
                for k in FLAGS:
                    if k in m and k not in notes:
                        notes.append(k)
            note = ", ".join("**{}**".format(n) for n in notes) if notes else "clean"
            if not s:
                if v in REFUSAL_EXPECTED:
                    note = "**200-779 refusal**" if not notes else note
                L.append("| {} | {} | – | – | – | – | – | {} | – | – |"
                         .format(v, VARIANTS.get(v, v), note))
            else:
                L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    v, VARIANTS.get(v, v), s["bram_18k"], s["bram36"], s["banks"],
                    s["words"], s["latency"], note, s["lut"], s["dsp"]))
        bf = BF.get(h)
        if bf:
            # Every field via .get(): the reference file carries different extras
            # per head count, and a missing key must degrade one cell, never cost
            # the whole report.
            def g(k, dash="–"):
                val = bf.get(k)
                return dash if val is None else val
            L.append("| — | **BarrierFlow** ({}, memory only) | {} | **{}** | – | {} | "
                     "{} (modelled) | {} | {}* | – |".format(
                         g("provenance", "provenance unknown"), g("bram18_equiv"),
                         g("bram36"), g("pool_words"), g("makespan_cycles"),
                         "legal by construction" if bf.get("legal_on", True)
                         else "INFEASIBLE on this part",
                         g("lut")))

    L.append("\n## The H axis\n")
    L.append("| variant | " + " | ".join("H={}".format(h) for h in hs) + " |")
    L.append("|---|" + "---:|" * len(hs))
    for v in sorted(VARIANTS):
        cells = []
        for h in hs:
            s = (results.get(h, {}).get(v) or {}).get("summary")
            if not s:
                cells.append("**refused**" if v in REFUSAL_EXPECTED else "–")
            else:
                mark = {True: "", False: " **(over)**", None: " (fit unknown)"}[s["fits"]]
                cells.append("{}{}".format(s["bram36"], mark))
        if any(c not in ("–",) for c in cells):
            L.append("| {} | ".format(VARIANTS[v]) + " | ".join(cells) + " |")
    if BF:
        L.append("| **BarrierFlow** | " + " | ".join(
            "**{}**".format(BF[h]["bram36"])
            if h in BF and BF[h].get("bram36") is not None else "–"
            for h in hs) + " |")

    L.append("\nBRAM36 on a `xc7a100t` is 135. Entries marked *(over)* exceed the "
             "device and were never placed or routed.\n")

    with open(args.md, "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote {}".format(args.md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
