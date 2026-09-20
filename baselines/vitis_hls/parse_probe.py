#!/usr/bin/env python3
"""
parse_probe.py -- BarrierFlow HLS baseline, stage 1

Reads every work/proj_v<N>/sol synthesis report produced by run_probe.tcl and
reports the four things the probe is about:

  * BRAM_18K and the Memory table -- did HLS replicate or bank the array,
    and did it do so without being asked?
  * achieved II                   -- did it serialize instead?
  * scheduling messages           -- did it say anything about memory ports?
  * failures                      -- did it refuse outright?

Vitis HLS hoists each pipelined loop into its own sub-module, so the loop
table lives in probe_Pipeline_<LOOP>_csynth.rpt, not in probe_csynth.rpt.
Every *_csynth.rpt in the report directory is scanned for loop rows.

Usage:  python parse_probe.py            (from baselines/vitis_hls/)
        python parse_probe.py --work D:\\somewhere\\work
"""

import argparse
import glob
import json
import os
import re
import sys

VARIANTS = {
    1:  "1 read/cycle, local BRAM (control)",
    2:  "2 reads/cycle, local BRAM",
    3:  "3 reads/cycle, local BRAM (disjoint thirds)",
    4:  "3 reads/cycle + cyclic factor=4 (naive partition)",
    5:  "3 reads/cycle + cyclic factor=3 (correct partition)",
    6:  "3 reads/cycle, array is a top-level argument",
    7:  "3 concurrent dataflow processes, argument array",
    8:  "3 concurrent dataflow processes, local array",
    9:  "transposed read, pitch 64, cyclic factor=4",
    10: "transposed read, pitch 65 (padded), cyclic factor=4",
    11: "row-major read, pitch 64, cyclic factor=4 (control)",
    12: "MIXED orders, pitch 64, no partition  <-- CORE PROBE",
    13: "MIXED orders, pitch 64, cyclic factor=4",
    14: "MIXED orders, pitch 65 (padded), cyclic factor=4",
    15: "3 dataflow processes + STABLE pragma (escape hatch)",
}

MSG_PAT = re.compile(
    r"(SCHED 204-(?:68|69|70|71)|XFORM 203-|HLS 200-(?:779|885|960|1000|1986|70|40)|"
    r"limited memory ports|memory port|II Violation|"
    r"Unable to schedule|Unable to enforce|"
    r"single reader|single writer|producer-consumer|multiple (?:readers|writers|fanout)|"
    r"failed dataflow checking|cannot be (?:partitioned|scheduled))",
    re.IGNORECASE,
)


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def table_rows(block):
    out = []
    for line in block.splitlines():
        s = line.strip()
        if not s.startswith("|") or set(s) <= set("+-| "):
            continue
        out.append([c.strip() for c in s.strip("|").split("|")])
    return out


def section(text, start_pat, end_pat=None):
    m = re.search(start_pat, text)
    if not m:
        return ""
    tail = text[m.end():]
    if end_pat:
        e = re.search(end_pat, tail)
        if e:
            return tail[: e.start()]
    return tail


def parse_loops(txt):
    loops = []
    for cells in table_rows(section(txt, r"\*\s*Loop:", r"={10,}")):
        if not cells or not cells[0].startswith(("-", "+", "o ")):
            continue
        name = cells[0].lstrip("-+o ").strip()
        if not name or name.lower() == "loop name" or len(cells) < 7:
            continue
        loops.append({
            "name": name,
            "latency_min": cells[1], "latency_max": cells[2],
            "iter_latency": cells[3],
            "ii_achieved": cells[4], "ii_target": cells[5],
            "trip_count": cells[6],
            "pipelined": cells[7] if len(cells) > 7 else "",
        })
    return loops


def parse_memories(txt):
    mems, total = [], None
    for cells in table_rows(section(txt, r"\*\s*Memory:", r"\*\s*FIFO:|={10,}")):
        if len(cells) < 9 or cells[0].lower() in ("memory",):
            continue
        rec = {"name": cells[0], "module": cells[1], "bram_18k": cells[2],
               "words": cells[-4], "bits": cells[-3], "banks": cells[-2]}
        if cells[0].lower() == "total":
            total = rec
        else:
            mems.append(rec)
    return mems, total


def parse_variant(pdir, top):
    rdir = os.path.join(pdir, "syn", "report")
    main_rpt = os.path.join(rdir, "{}_csynth.rpt".format(top))
    txt = read_text(main_rpt)
    if not txt:
        return None
    r = {}

    m = re.search(r"\|\s*ap_clk\s*\|\s*([\d.]+)\s*ns\s*\|\s*([\d.]+)\s*ns", txt)
    if m:
        r["clk_target_ns"] = float(m.group(1))
        r["clk_estimated_ns"] = float(m.group(2))
        r["fmax_estimated_mhz"] = round(1000.0 / float(m.group(2)), 1)

    lat = section(txt, r"\+ Latency:", r"\+ Detail:")
    for cells in table_rows(lat):
        if len(cells) >= 7 and cells[0].isdigit():
            r["latency_min"], r["latency_max"] = int(cells[0]), int(cells[1])
            r["pipeline_type"] = cells[-1]
            break

    util = section(txt, r"== Utilization Estimates", r"\+ Detail:")
    header = None
    for cells in table_rows(util):
        low = [c.lower() for c in cells]
        if "bram_18k" in low:
            header = low
            continue
        if header and cells[0].lower() in ("total", "available"):
            vals = {}
            for k, v in zip(header, cells):
                if k.strip() in ("bram_18k", "dsp", "dsp48e", "ff", "lut", "uram"):
                    try:
                        vals[k.strip()] = int(v)
                    except ValueError:
                        vals[k.strip()] = None
            r["util" if cells[0].lower() == "total" else "avail"] = vals
            if "util" in r and "avail" in r:
                break
    b = r.get("util", {}).get("bram_18k")
    if b is not None:
        r["bram36_equiv"] = (b + 1) // 2

    r["memories"], r["memory_total"] = parse_memories(txt)

    # loop tables live in the per-loop sub-module reports
    loops = parse_loops(txt)
    for sub in sorted(glob.glob(os.path.join(rdir, "{}_*_csynth.rpt".format(top)))):
        loops.extend(parse_loops(read_text(sub)))
    seen, uniq = set(), []
    for L in loops:
        if L["name"] not in seen:
            seen.add(L["name"])
            uniq.append(L)
    r["loops"] = uniq
    return r


def measured_loop(rep):
    """The loop the variant is actually about -- never FILL."""
    if not rep:
        return None
    cand = [L for L in rep.get("loops", []) if L["name"].upper() != "FILL"]
    for want in ("MAIN", "OUTER_INNER", "INNER", "R0"):
        for L in cand:
            if L["name"].upper() == want:
                return L
    return cand[0] if cand else None


def parse_log(pdir):
    hits, seen = [], set()
    for name in ("sol.log",):
        for line in read_text(os.path.join(pdir, name)).splitlines():
            s = re.sub(r"\s+", " ", line.strip())
            if s and MSG_PAT.search(s) and not s.startswith("INFO: [SCHED 204-11"):
                if s not in seen:
                    seen.add(s)
                    hits.append(s)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--top", default="probe")
    ap.add_argument("--json", default="probe_results.json")
    ap.add_argument("--md", default="probe_results.md")
    args = ap.parse_args()

    results = {}
    for v in sorted(VARIANTS):
        pdir = os.path.join(args.work, "proj_v{}".format(v), "sol")
        if not os.path.isdir(pdir):
            continue
        rep = parse_variant(pdir, args.top)
        results[v] = {
            "description": VARIANTS[v],
            "report_found": rep is not None,
            "report": rep,
            "messages": parse_log(pdir),
        }

    lines = ["# Stage-1 probe results\n",
             "Part `xc7a100tcsg324-1`, 10 ns target, `ram_t2p` binding on every array.\n",
             "| v | what | BRAM_18K | banks | loop | II | target II | trip | est ns |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for v in sorted(results):
        r, rep = results[v], results[v]["report"]
        if not rep:
            lines.append("| {} | {} | - | - | **REFUSED / no report** | - | - | - | - |"
                         .format(v, VARIANTS[v]))
            continue
        L = measured_loop(rep)
        banks = (rep.get("memory_total") or {}).get("banks", "-")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            v, VARIANTS[v], rep.get("util", {}).get("bram_18k", "-"), banks,
            L["name"] if L else "-", L["ii_achieved"] if L else "-",
            L["ii_target"] if L else "-", L["trip_count"] if L else "-",
            rep.get("clk_estimated_ns", "-")))

    lines.append("\n## Memory instances (what HLS actually built)\n")
    for v in sorted(results):
        rep = results[v]["report"]
        if not rep or not rep.get("memories"):
            continue
        lines.append("**v{}** -- {}\n".format(v, VARIANTS[v]))
        lines.append("| memory | module | BRAM_18K | words | bits | banks |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for m in rep["memories"]:
            lines.append("| {} | {} | {} | {} | {} | {} |".format(
                m["name"], m["module"], m["bram_18k"], m["words"], m["bits"], m["banks"]))
        lines.append("")

    lines.append("\n## Scheduling / transform messages\n")
    for v in sorted(results):
        msgs = results[v]["messages"]
        lines.append("**v{}** -- {}\n".format(v, VARIANTS[v]))
        lines.extend(["- `{}`".format(m) for m in msgs] if msgs else ["_none matched_"])
        lines.append("")

    with open(args.md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("=" * 100)
    print("{:<4} {:<52} {:>8} {:>6} {:>14} {:>4}".format(
        "v", "what", "BRAM18K", "banks", "loop", "II"))
    print("=" * 100)
    for v in sorted(results):
        rep = results[v]["report"]
        if not rep:
            print("{:<4} {:<52} {:>8} {:>6} {:>14} {:>4}".format(
                "v%d" % v, VARIANTS[v][:52], "-", "-", "REFUSED", "-"))
        else:
            L = measured_loop(rep)
            print("{:<4} {:<52} {:>8} {:>6} {:>14} {:>4}".format(
                "v%d" % v, VARIANTS[v][:52],
                rep.get("util", {}).get("bram_18k", "-"),
                (rep.get("memory_total") or {}).get("banks", "-"),
                L["name"] if L else "-", L["ii_achieved"] if L else "-"))
        for m in results[v]["messages"]:
            if re.search(r"200-779|200-885|204-69|II Violation", m):
                print("      ! " + m[:160])
    print("=" * 100)
    print("wrote {} and {}".format(args.md, args.json))
    return 0


if __name__ == "__main__":
    sys.exit(main())
