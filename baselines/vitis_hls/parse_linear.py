#!/usr/bin/env python3
"""
parse_linear.py -- BarrierFlow HLS baseline, stage 2

Reuses stage 1's parsers (parse_probe.py) and reports the stage 2 comparison.

Per HLS_BASELINE.md section 4, only BRAM and port-legality are comparable
against BarrierFlow.  LUT and DSP are printed because they are needed to spot
memory migrating out of BRAM into LUTRAM -- NOT as a comparison, since
BarrierFlow's figures cover the memory system only and model the compute
engines rather than synthesizing them.

Usage:  python parse_linear.py           (from baselines/vitis_hls/)
"""

import argparse
import json
import math
import os
import sys

import parse_probe as pp   # stage 1 harness, reused

TOP = "linear_attention"

VARIANTS = {
    1:  "A0  monolithic, local copies, NO pragmas",
    2:  "A1  monolithic, local copies, pipeline",
    3:  "A2  + array_partition cyclic factor=4 dim=2",
    4:  "A3  + array_partition complete dim=2 (Xilinx idiom)",
    5:  "A4  + complete dim=2 + unroll 8",
    6:  "A5  kv/ksum fused by hand, pipeline",
    7:  "A6  kv/ksum fused + complete dim=2",
    8:  "B1  inputs as interfaces, pipeline",
    9:  "B2  inputs as interfaces + complete dim=2",
    10: "C1  DATAFLOW, Kp and Qp shared  <-- expect 200-779",
    11: "C2  DATAFLOW, Kp and Qp duplicated by hand",
    12: "D1  flat pool layout, pipeline",
    13: "A7  16 LANES: tailored cyclic-16 + unroll 16",
    14: "C3  16 LANES + dataflow + duplication  <-- head-to-head",
}

# BarrierFlow, measured, round v10, post-route, OOC per pool (HLS_BASELINE.md s4)
BF = {
    "bram36": 33,
    "bram18_equiv": 66,
    "lut": 3677,
    "fmax_mhz": 114.1,
    "makespan_cycles": 70941,
    "pool_words": 28800 + 128,
}

# The tensor set BarrierFlow's two pools hold (HLS_BASELINE.md s3):
#   pool_0 = Kp, V, Qp, SV, sK, num, out   pool_1 = inv
# Allocated separately, with no lifetime aliasing, that is:
TENSOR_WORDS = {
    "Kp": 128 * 64, "V": 128 * 64, "Qp": 128 * 64,
    "SV": 64 * 64, "sK": 64, "num": 128 * 64, "out": 128 * 64, "inv": 128,
}
IDEAL_WORDS = sum(TENSOR_WORDS.values())
OUT_WORDS = TENSOR_WORDS["out"]

# Variants that copy the inputs into internal arrays, so their measured word
# count covers the same tensors BarrierFlow pools.  STRUCT 2 (v8, v9) leaves
# Kp/V/Qp outside as interfaces and is not footprint-comparable.
STRUCT1_VARIANTS = (1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14)


def summarize(rep):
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
        "pct_bram": (None if not (b18 and av.get("bram_18k"))
                     else round(100.0 * b18 / av["bram_18k"])),
        "pct_lut": (None if not (u.get("lut") and av.get("lut"))
                    else round(100.0 * u["lut"] / av["lut"])),
        "fits": (None if not (b18 and av.get("bram_18k") and u.get("lut") and av.get("lut"))
                 else (b18 <= av["bram_18k"] and u["lut"] <= av["lut"])),
        "mem_time": (None if not (b18 and rep.get("latency_max"))
                     else ((b18 + 1) // 2) * rep["latency_max"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work_linear")
    ap.add_argument("--json", default="linear_results.json")
    ap.add_argument("--md", default="linear_results.md")
    args = ap.parse_args()

    results = {}
    for v in sorted(VARIANTS):
        pdir = os.path.join(args.work, "proj_v{}".format(v), "sol")
        if not os.path.isdir(pdir):
            continue
        rep = pp.parse_variant(pdir, TOP)
        results[v] = {
            "description": VARIANTS[v],
            "report_found": rep is not None,
            "summary": summarize(rep),
            "report": rep,
            "messages": pp.parse_log(pdir),
        }

    if not results:
        print("no projects under {} -- run run_linear.tcl first".format(args.work))
        return 1

    # ---------------- console ----------------
    print("=" * 108)
    print("BarrierFlow HLS baseline, stage 2 -- linear attention "
          "N=128 Df=Dv=64 ap_fixed<32,16> xc7a100tcsg324-1 @10ns")
    print("=" * 108)
    hdr = "{:<4} {:<44} {:>7} {:>6} {:>5} {:>9} {:>7} {:>5} {:>6} {:>9}"
    print(hdr.format("v", "variant", "BRAM18", "BRAM36", "%dev",
                     "latency", "LUT*", "%LUT", "fits?", "BRAM36xcy"))
    print("-" * 108)
    for v in sorted(results):
        s = results[v]["summary"]
        if not s:
            print(hdr.format("v%d" % v, VARIANTS[v][:44], "-", "-", "-",
                             "REFUSED", "-", "-", "-", "-"))
        else:
            print(hdr.format(
                "v%d" % v, VARIANTS[v][:44],
                s["bram_18k"] if s["bram_18k"] is not None else "-",
                s["bram36"] if s["bram36"] is not None else "-",
                "{}%".format(s["pct_bram"]) if s["pct_bram"] is not None else "-",
                s["latency"] if s["latency"] is not None else "-",
                s["lut"] if s["lut"] is not None else "-",
                "{}%".format(s["pct_lut"]) if s["pct_lut"] is not None else "-",
                {True: "yes", False: "NO", None: "-"}[s["fits"]],
                "{:.1f}M".format(s["mem_time"] / 2e6) if s["mem_time"] else "-"))
        for m in results[v]["messages"]:
            if any(k in m for k in ("200-779", "200-885", "204-69", "II Violation",
                                    "200-880", "203-712")):
                print("      ! " + m[:150])
    print("-" * 108)
    print(hdr.format("BF", "BarrierFlow (post-route, memory system only)",
                     BF["bram18_equiv"], BF["bram36"], "24%",
                     BF["makespan_cycles"], BF["lut"], "6%", "yes",
                     "{:.1f}M".format(BF["bram36"] * BF["makespan_cycles"] / 1e6)))
    print("=" * 108)
    print("* LUT is NOT comparable (HLS_BASELINE.md s4): BarrierFlow's figure is the")
    print("  memory system only, with compute engines modelled rather than synthesized.")
    print("  It is shown here to catch arrays migrating out of BRAM into LUTRAM --")
    print("  a variant with low BRAM and a large LUT jump has not saved memory.")
    print("  BarrierFlow's latency is a MODEL figure and its F_max an OOC floor.")
    print("  BRAM and port-legality are the comparable columns.")
    print("  'fits?' is BRAM18 and LUT against the part's own Available row.  A design")
    print("  over 100% was never placed or routed, so its figures are csynth estimates")
    print("  for something that does not exist -- but 244% is decisive on its own.")
    print("  BRAM36xcy is the memory-time product: BRAM36 x latency, lower is better.")
    print("  It is the only single number that compares points at different throughputs.")
    print()
    print("Footprint decomposition (32-bit words), same tensor set as BarrierFlow's pools:")
    print("  {:>7}  every tensor allocated separately, no lifetime aliasing"
          .format(IDEAL_WORDS))
    print("  {:>7}  BarrierFlow pools (7 tensors aliased into pool_0, plus inv)"
          .format(BF["pool_words"]))
    best = [(results[v]["summary"]["words"] + OUT_WORDS, v) for v in results
            if v in STRUCT1_VARIANTS and results[v]["summary"]
            and results[v]["summary"]["words"]]
    if best:
        w, bv = min(best)
        print("  {:>7}  smallest comparable HLS variant (v{}), internal arrays + out"
              .format(w, bv))
        print("           (out is a port in HLS but lives in BarrierFlow's pool_0,")
        print("            so its {} words are added to make the sets match)"
              .format(OUT_WORDS))
        print("  HLS / BarrierFlow footprint ratio: {:.2f}x".format(
            w / float(BF["pool_words"])))
        print("  -> that ratio is LIFETIME ALIASING, not port contention.")
        print("     Port cost is the BRAM a variant spends above its own word count.")
    else:
        best = None

    # ---------------- markdown ----------------
    L = ["# Stage-2 results -- linear attention vs Vitis HLS\n",
         "N=128, Df=Dv=64, `ap_fixed<32,16>`, `xc7a100tcsg324-1`, 10 ns target.\n",
         "Only **BRAM** and **port-legality** are comparable against BarrierFlow "
         "(HLS_BASELINE.md s4). LUT/DSP are listed to detect BRAM->LUTRAM migration, "
         "not as a comparison.\n",
         "| v | variant | BRAM18 | BRAM36 | banks | words | latency | II notes | LUT* | DSP* |",
         "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for v in sorted(results):
        s, msgs = results[v]["summary"], results[v]["messages"]
        note = "refused" if not s else (
            "II violation" if any("200-885" in m or "204-69" in m for m in msgs) else "clean")
        if any("200-779" in m for m in msgs):
            note = "**200-779 refusal**"
        if not s:
            L.append("| {} | {} | – | – | – | – | – | {} | – | – |".format(v, VARIANTS[v], note))
        else:
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                v, VARIANTS[v], s["bram_18k"], s["bram36"], s["banks"], s["words"],
                s["latency"], note, s["lut"], s["dsp"]))
    L.append("| — | **BarrierFlow** (measured, post-route, memory only) | {} | **{}** | – | {} | {} (modelled) | legal by construction | {}* | – |"
             .format(BF["bram18_equiv"], BF["bram36"], BF["pool_words"],
                     BF["makespan_cycles"], BF["lut"]))

    L.append("\n## Footprint decomposition\n")
    L.append("| | 32-bit words |")
    L.append("|---|---:|")
    L.append("| every tensor allocated separately (no lifetime aliasing) | {} |".format(IDEAL_WORDS))
    L.append("| BarrierFlow pools (7 tensors aliased into pool_0, plus inv) | {} |".format(BF["pool_words"]))
    if best:
        L.append("| smallest comparable HLS variant (v{}), internal arrays + `out` | {} |"
                 .format(bv, w))
        L.append("\nThe HLS/BarrierFlow ratio of **{:.2f}x** is lifetime aliasing, not port "
                 "contention: HLS never overlays two tensors in one memory. `out` is a port "
                 "in HLS but sits in BarrierFlow's pool_0, so its {} words are added to make "
                 "the tensor sets match. Variants 8 and 9 leave Kp/V/Qp outside as interfaces "
                 "and are not footprint-comparable.\n"
                 .format(w / float(BF["pool_words"]), OUT_WORDS))

    L.append("\n## Memory instances per variant\n")
    for v in sorted(results):
        rep = results[v]["report"]
        if not rep or not rep.get("memories"):
            continue
        L.append("**v{}** — {}\n".format(v, VARIANTS[v]))
        L.append("| memory | module | BRAM_18K | words | bits | banks |")
        L.append("|---|---|---:|---:|---:|---:|")
        for m in rep["memories"]:
            L.append("| {} | {} | {} | {} | {} | {} |".format(
                m["name"], m["module"], m["bram_18k"], m["words"], m["bits"], m["banks"]))
        L.append("")

    L.append("\n## All loops, per variant\n")
    for v in sorted(results):
        rep = results[v]["report"]
        if not rep or not rep.get("loops"):
            continue
        L.append("**v{}** — {}\n".format(v, VARIANTS[v]))
        L.append("| loop | lat min | lat max | iter lat | II achieved | II target | trip |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for lp in rep["loops"]:
            L.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                lp["name"], lp["latency_min"], lp["latency_max"], lp["iter_latency"],
                lp["ii_achieved"], lp["ii_target"], lp["trip_count"]))
        L.append("")

    L.append("\n## Scheduling / transform messages\n")
    for v in sorted(results):
        L.append("**v{}** — {}\n".format(v, VARIANTS[v]))
        msgs = results[v]["messages"]
        L.extend(["- `{}`".format(m) for m in msgs] if msgs else ["_none matched_"])
        L.append("")

    with open(args.md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("\nwrote {} and {}".format(args.md, args.json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
