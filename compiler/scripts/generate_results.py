#!/usr/bin/env python3
"""Regenerate the BarrierFlow Python-core analytical results from source.

The script records the scheduling backend and status for every point.  Use
``--backend ortools`` for the release CP-SAT run; ``--backend portable`` is a
deterministic legality-first fallback for environments where OR-Tools cannot be
installed, and it does not claim solver-certified optimality.

Beyond the baseline tables this also emits, because the evaluation plan asks
for them: the RQ3 aliasing ablation, the RQ4 joint-vs-staged comparison, and
the Milestone-3 optimality gap against exhaustive enumeration on tiny graphs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from barrierflow.models.resource_model import TARGETS
from barrierflow.experiments.run_baselines import (
    run_linear_attention_comparison,
    run_synthetic_comparison,
    run_dense_attention_comparison,
    run_multiquery_comparison,
    run_nystrom_comparison,
)
from barrierflow.experiments.ablations import (
    aliasing_ablation, joint_ablation, format_ablations,
)


def _row(r):
    return {
        "makespan": r.makespan,
        "bram": r.bram,
        "dsp": r.dsp,
        "violations": r.port_violations,
        "feasible": r.is_feasible,
        "solver_status": r.solver_status,
        "solver_backend": r.solver_backend,
        "resource_usage": asdict(r.resource_usage) if r.resource_usage else None,
    }


def _table(results):
    rows = []
    for key in ("sequential", "parallel_ideal", "parallel_naive",
                "heuristic_bank", "heuristic_mirror", "barrierflow"):
        r = results[key]
        rows.append(
            f"| {r.name} | {r.makespan} | "
            f"{'N/A' if r.bram is None else r.bram} | "
            f"{'N/A' if r.dsp is None else r.dsp} | "
            f"{'N/A' if r.port_violations is None else r.port_violations} | "
            f"{'YES' if r.is_feasible else 'NO'} |"
        )
    return "\n".join([
        "| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |",
        "|---|---:|---:|---:|---:|:---:|",
        *rows,
    ])


def _summary(results):
    seq, bf, ideal = results["sequential"], results["barrierflow"], results["parallel_ideal"]
    naive = results["parallel_naive"]
    out = [
        f"- Speedup vs Sequential: **{seq.makespan / bf.makespan:.4f}x** "
        f"(ceiling set by the DAG: **{seq.makespan / ideal.makespan:.4f}x**)",
        f"- Efficiency vs infinite-port lower bound: **{ideal.makespan / bf.makespan:.4f}**",
        f"- RQ1, illegal cycles in the DAG-legal parallel schedule: "
        f"**{ideal.port_violations} / {ideal.makespan} = "
        f"{100.0 * ideal.port_violations / max(1, ideal.makespan):.1f}%**",
    ]
    if naive.bram is not None and bf.bram is not None:
        out.append(
            f"- RQ2, price of legality at equal makespan: "
            f"**{bf.bram - naive.bram:+d} BRAM36** vs Parallel-Naive "
            f"({naive.bram} illegal -> {bf.bram} legal), "
            f"**{bf.dsp - naive.dsp:+d} DSP**"
        )
    if seq.bram is not None and bf.bram is not None:
        out.append(f"- BRAM delta vs Sequential: **{bf.bram - seq.bram:+d} tiles**")
    out.append(f"- Solver: `{bf.solver_backend}` / `{bf.solver_status}`")
    return "\n".join(out)


def _streaming_ablation(backend: str, target):
    """§14: what FIFO conversion buys, where it is legal at all."""
    from barrierflow.solver.stream_convert import apply_streaming
    from barrierflow.solver.optimize import optimize
    from barrierflow.verify.golden import (
        verify_fifo_occupancy, verify_physical_memory_mapping, simulate_memory_plan,
    )
    from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join
    from barrierflow.experiments.dense_attention import build_dense_attention_graph
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph

    cases = [
        ("synthetic_2br", lambda: build_synthetic_fork_join(2, 4096, 4096)),
        ("synthetic_3br", lambda: build_synthetic_fork_join(3, 4096, 4096)),
        ("synthetic_4br", lambda: build_synthetic_fork_join(4, 4096, 4096)),
        ("dense_64_32", lambda: build_dense_attention_graph(64, 32)),
        ("linear_128_64_64", lambda: build_linear_attention_graph(128, 64, 64)),
        ("multiquery_h2", lambda: build_multiquery_attention_graph(heads=2, N=64, Df=32, Dv=32)),
    ]
    from barrierflow.solver.optimize import optimize_with_streaming

    rows = []
    for name, build in cases:
        base = build()
        rb = optimize(base, target, max_iterations=10, timeout_s=60, solver_backend=backend)

        # Streaming is evaluated, not assumed: pinning a streamed region's rate
        # interacts with the global budget, so the choice (including "don't")
        # is made by comparing legal designs.
        rs, g, applied = optimize_with_streaming(
            build, target, solver_backend=backend, timeout_s=60)
        verified = (not verify_fifo_occupancy(g)
                    and verify_physical_memory_mapping(g, rs.memory_plan)
                    and not simulate_memory_plan(g, rs.memory_plan))
        rows.append({
            "workload": name,
            "fifos": len(applied),
            "materialized_makespan": rb.makespan,
            "materialized_bram": rb.resource_usage.bram,
            "streamed_makespan": rs.makespan if applied else None,
            "streamed_bram": rs.resource_usage.bram if applied else None,
            "fifo_depths": {t: p.fifo_depth for t, p in g.streamed_tensors.items()},
            "verified": verified if applied else None,
            "chosen": "streamed" if applied else "materialized",
        })
    return rows


def _copy_replication_ablation(backend: str):
    """§13.1: price copy-after-produce against the pool-level policies."""
    from barrierflow.solver.copy_replication import apply_copy_after_produce
    from barrierflow.solver.optimize import optimize
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph

    target = TARGETS["xc7a200t"]   # large enough that BRAM is not the binding limit
    rows = []
    for reps in (1, 2, 3):
        g = build_multiquery_attention_graph(heads=3, N=64, Df=32, Dv=32)
        copies = {}
        if reps > 1:
            rep = apply_copy_after_produce(g, "SV", replicas=reps)
        r = optimize(g, target, max_iterations=10, timeout_s=60, solver_backend=backend)
        if reps > 1:
            copies = {n: g.get_schedule_entry(n).finish - g.get_schedule_entry(n).start
                      for n in rep.copy_ops}
        rows.append({"replicas": reps, "makespan": r.makespan,
                     "bram": r.resource_usage.bram, "dsp": r.resource_usage.dsp,
                     "status": r.solver_status, "copy_latency": copies,
                     "target": target.name})
    return rows


def _optimality_gaps(backend: str):
    """Milestone 3: measure the heuristic against a complete enumeration."""
    from barrierflow.analysis.critical_path import compute_asap
    from barrierflow.solver.memory_planner import plan_memory
    from barrierflow.solver.exhaustive import optimality_gap
    from barrierflow.solver.cpsat_oracle import solve_schedule_detailed
    from barrierflow.experiments.multibranch_synthetic import build_synthetic_fork_join

    target = TARGETS["xc7a100t"]
    rows = []
    for branches, work in [(2, 16), (2, 24), (2, 32), (3, 12), (3, 16), (4, 12)]:
        g = build_synthetic_fork_join(num_branches=branches, work_per_branch=work,
                                      shared_tensor_size=work)
        for n, op in g.operations.items():
            g.set_schedule(n, min(range(len(op.configs)), key=lambda i: op.configs[i].latency), 0)
        for n, s in compute_asap(g).items():
            g.set_schedule(n, g.get_operation(n).selected_config, s)
        mem = plan_memory(g, target)
        r = solve_schedule_detailed(g, target, mem, timeout_s=30, backend=backend)
        if r.schedule is None:
            rows.append({"branches": branches, "work": work, "heuristic": None,
                         "optimum": None, "gap": None, "exhausted": None})
            continue
        gap, ref = optimality_gap(g, target, mem, r.objective)
        rows.append({
            "branches": branches, "work": work, "ops": g.num_operations,
            "heuristic": r.objective, "optimum": ref.makespan,
            "gap": gap, "exhausted": ref.exhausted, "evaluations": ref.evaluated,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("auto", "ortools", "portable"), default="ortools")
    ap.add_argument("--target", default="xc7a100t", choices=sorted(TARGETS))
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    target = TARGETS[args.target]
    bk = args.backend

    workloads: dict[str, dict] = {}
    print("\n=== Linear attention (N=128, Df=Dv=64) ===")
    workloads["linear_128_64_64"] = run_linear_attention_comparison(128, 64, 64, bk, target)
    print("\n=== Dense attention (N=64, d=32) ===")
    workloads["dense_64_32"] = run_dense_attention_comparison(64, 32, bk, target)
    print("\n=== Nystrom attention (N=64, d=32, m=16) ===")
    workloads["nystrom_64_32_16"] = run_nystrom_comparison(64, 32, 16, bk, target)
    for h in (2, 3):
        print(f"\n=== Multi-query attention, {h} heads (N=64, Df=Dv=32) ===")
        workloads[f"multiquery_h{h}"] = run_multiquery_comparison(h, 64, 32, 32, bk, target)
    for b in (2, 3, 4):
        print(f"\n=== Synthetic fork-join, {b} branches (work=4096) ===")
        workloads[f"synthetic_{b}br_4096"] = run_synthetic_comparison(b, 4096, 4096, bk, target)
    print("\n=== Synthetic fork-join, 2 branches (work=8192) ===")
    workloads["synthetic_2br_8192"] = run_synthetic_comparison(2, 8192, 8192, bk, target)

    print("\n=== Ablations ===")
    from barrierflow.experiments.linear_attention import build_linear_attention_graph
    from barrierflow.experiments.multiquery_attention import build_multiquery_attention_graph
    alias = aliasing_ablation(build_linear_attention_graph(128, 64, 64), target)
    joint = joint_ablation(build_multiquery_attention_graph, target=target,
                           solver_backend=bk, heads=2, N=64, Df=32, Dv=32)
    print(format_ablations(alias, joint))

    print("\n=== Streaming / FIFO conversion (§14) ===")
    streaming = _streaming_ablation(bk, target)
    for row in streaming:
        if row["streamed_makespan"] is None:
            print(f"  {row['workload']:<18} materialized kept "
                  f"(makespan {row['materialized_makespan']}, BRAM {row['materialized_bram']})")
        else:
            print(f"  {row['workload']:<18} {row['fifos']} FIFOs  "
                  f"makespan {row['materialized_makespan']} -> {row['streamed_makespan']}  "
                  f"BRAM {row['materialized_bram']} -> {row['streamed_bram']}  "
                  f"verified={row['verified']}")

    print("\n=== Copy-after-produce replication (§13.1) ===")
    copy_rows = _copy_replication_ablation(bk)
    for row in copy_rows:
        print(f"  R={row['replicas']} on {row['target']}: makespan={row['makespan']} "
              f"bram={row['bram']} dsp={row['dsp']} copy_latency={row['copy_latency']}")

    print("\n=== Optimality gap vs exhaustive enumeration ===")
    gaps = _optimality_gaps(bk)
    for row in gaps:
        print(f"  {row['branches']}br work={row['work']:3} ops={row.get('ops')} "
              f"heuristic={row['heuristic']} optimum={row['optimum']} "
              f"gap={row['gap']} exhausted={row['exhausted']}")

    raw = {
        "backend_requested": bk,
        "target": target.name,
        "workloads": {k: {n: _row(v) for n, v in r.items()} for k, r in workloads.items()},
        "ablation_rq3_aliasing": asdict(alias),
        "ablation_rq4_joint": {k: asdict(v) for k, v in joint.items()},
        "optimality_gaps": gaps,
        "streaming_ablation": streaming,
        "copy_replication_ablation": copy_rows,
    }
    (outdir / "generated_results.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")

    lines = [
        "# BarrierFlow — Generated Python-Core Results",
        "",
        f"Target: `{target.name}` · requested backend: `{bk}` · "
        f"observed backend: `{workloads['linear_128_64_64']['barrierflow'].solver_backend}` · "
        f"status: `{workloads['linear_128_64_64']['barrierflow'].solver_status}`",
        "",
    ]
    titles = {
        "linear_128_64_64": "Linear attention — N=128, Df=Dv=64",
        "dense_64_32": "Dense (softmax) attention — N=64, d=32",
        "nystrom_64_32_16": "Nyström attention — N=64, d=32, m=16",
        "multiquery_h2": "Multi-query attention — 2 heads, N=64, Df=Dv=32",
        "multiquery_h3": "Multi-query attention — 3 heads, N=64, Df=Dv=32",
        "synthetic_2br_4096": "Synthetic fork-join — 2 branches, work=4096",
        "synthetic_3br_4096": "Synthetic fork-join — 3 branches, work=4096",
        "synthetic_4br_4096": "Synthetic fork-join — 4 branches, work=4096",
        "synthetic_2br_8192": "Synthetic fork-join — 2 branches, work=8192",
    }
    for key, res in workloads.items():
        lines += [f"## {titles.get(key, key)}", "", _table(res), "", _summary(res), ""]

    lines += ["## Ablations", "", "```", format_ablations(alias, joint), "```", ""]
    lines += [
        "## Streaming / FIFO conversion (§14)",
        "",
        "| Workload | FIFOs | Makespan (materialized → streamed) | BRAM36 (materialized → streamed) | Verified |",
        "|---|---:|---|---|:---:|",
    ]
    for r in streaming:
        if r["streamed_makespan"] is None:
            lines.append(
                f"| {r['workload']} | 0 | {r['materialized_makespan']:,} "
                f"(materialized kept) | {r['materialized_bram']} | — |")
        else:
            lines.append(
                f"| {r['workload']} | {r['fifos']} | "
                f"{r['materialized_makespan']:,} → **{r['streamed_makespan']:,}** | "
                f"{r['materialized_bram']} → **{r['streamed_bram']}** | "
                f"{'YES' if r['verified'] else 'NO'} |")
    lines += [
        "",
        "## Copy-after-produce replication (§13.1)",
        "",
        "| Copies of `SV` | Makespan | BRAM36 | DSP | Copy latency (cycles) |",
        "|---:|---:|---:|---:|---|",
    ]
    for r in copy_rows:
        lat = ", ".join(f"{k}={v}" for k, v in r["copy_latency"].items()) or "—"
        lines.append(f"| {r['replicas']} | {r['makespan']:,} | {r['bram']} | {r['dsp']} | {lat} |")
    lines.append("")
    lines += [
        "## Optimality gap vs exhaustive enumeration",
        "",
        "| Branches | Work | Ops | Heuristic | Exhaustive optimum | Gap | Space exhausted |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in gaps:
        gap_txt = "n/a" if r["gap"] is None else format(r["gap"], ".4f")
        ops_txt = r.get("ops", "")
        lines.append(
            f"| {r['branches']} | {r['work']} | {ops_txt} | {r['heuristic']} | "
            f"{r['optimum']} | {gap_txt} | {'YES' if r['exhausted'] else 'NO'} |"
        )
    (outdir / "generated_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {outdir/'generated_results.json'} and {outdir/'generated_results.md'}")


if __name__ == "__main__":
    main()
