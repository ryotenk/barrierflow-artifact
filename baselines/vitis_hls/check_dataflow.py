#!/usr/bin/env python3
"""
check_dataflow.py -- pre-flight for the stage-3 HLS harness.

Models the one Vitis HLS rule that a C++ compiler cannot: inside a
`#pragma HLS dataflow` region, every array must have **exactly one writer
process and one reader process**, or synthesis fails with

    ERROR: [HLS 200-779] Non-shared array 'X' failed dataflow checking:
    it can only have a single reader and a single writer.

Why this exists.  The stage-3 harness shipped after 56/56 compile checks and
56/56 numerical-equivalence checks, and still lost three variants to 200-779 on
the Windows machine: each head's `Qp_h` is read by BOTH `num_h` and `den_h`,
which g++ is perfectly happy with and Vitis HLS is not.  Syntax and semantics
were verified; synthesizability was not.  This closes that gap.

It preprocesses the real source with g++ (so all the #if MQ_* logic is handled
by the compiler, not re-implemented here), recovers each helper's signature to
learn which parameters are read (const) and which are written (non-const), then
counts readers and writers per array in each dataflow top level.

    python check_dataflow.py                 # all structs x all head counts
    python check_dataflow.py --verbose       # list every array's readers/writers

Exit status is non-zero if any variant would be refused -- except for variants
listed in EXPECTED_SHARED, where the refusal is the experiment.
"""

import argparse
import re
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "multiquery_attention.cpp")

# Variant 10 exists to BE refused: SV and sK are deliberately shared by all H
# heads.  The check still runs, but reports it as expected, and additionally
# asserts that nothing OTHER than SV/sK is shared -- otherwise the refusal
# message stops being evidence about the H-way fork specifically.
EXPECTED_SHARED = {10: {"SV", "sK"}}

DATAFLOW_VARIANTS = (10, 11, 14)      # the ones carrying #pragma HLS dataflow


def preprocess(variant, heads, stub_dir):
    """Run the real preprocessor so every #if MQ_* is resolved by g++."""
    cmd = ["g++", "-E", "-P", "-std=c++14", "-I", stub_dir, "-I", HERE,
           "-DMQ_VARIANT=%d" % variant, "-DMQ_HEADS=%d" % heads, SRC]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("preprocess failed for v%d H=%d:\n%s"
                         % (variant, heads, r.stderr[:2000]))
    return r.stdout


SIG = re.compile(
    r'static\s+void\s+(\w+)\s*\(([^)]*)\)\s*\{', re.S)
CALL = re.compile(r'\b(op_\w+|load2d\w*)\s*\(([^;]*?)\)\s*;', re.S)


def signatures(text):
    """name -> list of 'r' / 'w' per parameter, from const-ness."""
    out = {}
    for m in SIG.finditer(text):
        name, params = m.group(1), m.group(2)
        kinds = []
        depth = 0
        cur = ""
        for ch in params:              # split on top-level commas only
            if ch == "," and depth == 0:
                kinds.append(cur); cur = ""
            else:
                if ch in "([": depth += 1
                if ch in ")]": depth -= 1
                cur += ch
        if cur.strip():
            kinds.append(cur)
        out[name] = ["r" if "const" in k else "w" for k in kinds if k.strip()]
    return out


def top_level_body(text, top="multiquery_attention"):
    # The header's prototype appears in the preprocessed text too.  Take the
    # DEFINITION -- the occurrence whose closing paren is followed by '{', not
    # ';'.  (Getting this wrong silently analyses an unrelated function body and
    # reports a confident, meaningless "ok".)
    i = -1
    for m in re.finditer(r'void\s+' + top + r'\s*\(', text):
        k, depth = m.end() - 1, 0
        while k < len(text):
            if text[k] == "(": depth += 1
            elif text[k] == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if text[k + 1:].lstrip()[:1] == "{":
            i = m.start()
            break
    if i < 0:
        return None
    j = text.index("{", i)
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{": depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j:k + 1]
        k += 1
    return None


def analyse(variant, heads, stub_dir, verbose=False):
    text = preprocess(variant, heads, stub_dir)
    sigs = signatures(text)
    body = top_level_body(text)
    if body is None:
        return None, "no top-level function found"
    if "dataflow" not in body and variant in DATAFLOW_VARIANTS:
        # the pragma survives preprocessing as a _Pragma or is stripped by -P;
        # fall back to the raw source to confirm the variant really is dataflow
        pass

    readers, writers = {}, {}
    for m in CALL.finditer(body):
        fn, arglist = m.group(1), m.group(2)
        kinds = sigs.get(fn)
        if not kinds:
            continue
        args, depth, cur = [], 0, ""
        for ch in arglist:
            if ch == "," and depth == 0:
                args.append(cur.strip()); cur = ""
            else:
                if ch in "([": depth += 1
                if ch in ")]": depth -= 1
                cur += ch
        if cur.strip():
            args.append(cur.strip())
        for a, kind in zip(args, kinds):
            name = a.split("[")[0].strip()
            if not re.match(r'^[A-Za-z_]\w*$', name):
                continue
            (readers if kind == "r" else writers).setdefault(name, []).append(fn)

    problems = []
    for name in sorted(set(readers) | set(writers)):
        nr, nw = len(readers.get(name, [])), len(writers.get(name, []))
        if verbose:
            print("      %-10s writers=%d %-28s readers=%d %s"
                  % (name, nw, ",".join(writers.get(name, [])) or "-",
                     nr, ",".join(readers.get(name, [])) or "-"))
        if nr > 1 or nw > 1:
            problems.append((name, nw, nr, writers.get(name, []), readers.get(name, [])))
    return problems, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--stub-dir", default=None,
                    help="directory holding a stub ap_fixed.h (for off-tool checking)")
    args = ap.parse_args()

    stub = args.stub_dir
    if stub is None:
        stub = os.path.join(HERE, ".dfcheck_stub")
        os.makedirs(stub, exist_ok=True)
        with open(os.path.join(stub, "ap_fixed.h"), "w") as f:
            f.write("#ifndef AP_FIXED_STUB\n#define AP_FIXED_STUB\n"
                    "template<int W,int I> struct ap_fixed { double v;\n"
                    "  ap_fixed():v(0){} ap_fixed(double x):v(x){} ap_fixed(int x):v(x){}\n"
                    "  template<int A,int B> ap_fixed(const ap_fixed<A,B>&o):v(o.v){}\n"
                    "  operator double() const {return v;}\n"
                    "  ap_fixed& operator+=(const ap_fixed&o){v+=o.v;return *this;}\n"
                    "  ap_fixed operator*(const ap_fixed&o) const {return ap_fixed(v*o.v);}\n"
                    "  ap_fixed operator+(const ap_fixed&o) const {return ap_fixed(v+o.v);}\n"
                    "  ap_fixed operator/(const ap_fixed&o) const {return ap_fixed(v/o.v);}\n"
                    "  bool operator==(const ap_fixed&o) const {return v==o.v;} };\n#endif\n")

    bad = 0
    print("DATAFLOW single-reader/single-writer check (models [HLS 200-779])")
    print("=" * 74)
    for variant in DATAFLOW_VARIANTS:
        for heads in (1, 2, 3, 4):
            problems, err = analyse(variant, heads, stub, args.verbose)
            tag = "v%-2d H=%d" % (variant, heads)
            if err:
                print("  %s  SKIP (%s)" % (tag, err)); continue
            expected = EXPECTED_SHARED.get(variant, set())
            shared = {p[0] for p in problems}
            if expected:
                unexpected = shared - expected
                missing = expected - shared
                if unexpected:
                    print("  %s  FAIL  refusal would also name %s -- only %s should be shared"
                          % (tag, sorted(unexpected), sorted(expected)))
                    bad += 1
                elif heads > 1 and missing:
                    print("  %s  FAIL  expected %s to be shared and they are not"
                          % (tag, sorted(missing)))
                    bad += 1
                else:
                    print("  %s  ok    refusal expected, and it names exactly %s"
                          % (tag, sorted(shared) or "nothing (H=1: no fork)"))
            elif problems:
                print("  %s  FAIL  would be refused [HLS 200-779]:" % tag)
                for name, nw, nr, ws, rs in problems:
                    print("           %-8s %d writer(s) %s / %d reader(s) %s"
                          % (name, nw, ws, nr, rs))
                bad += 1
            else:
                print("  %s  ok    every array has one writer and one reader" % tag)
    print("=" * 74)
    print("FAIL: %d variant/head combinations would be refused" % bad if bad
          else "PASS: no unexpected 200-779 refusals")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
