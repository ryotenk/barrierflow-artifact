# BarrierFlow — Generated Python-Core Results

Target: `xc7a100t` · requested backend: `ortools` · observed backend: `ortools` · status: `OPTIMAL`

## Linear attention — N=128, Df=Dv=64

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 72557 | 112 | 64 | 0 | YES |
| Parallel-Ideal | 70941 | N/A | N/A | 6340 | NO |
| Parallel-Naive | 70941 | 95 | 64 | 6340 | NO |
| Heuristic-Bank | 70941 | 160 | 64 | 1024 | NO |
| Heuristic-Mirror | 70941 | 224 | 64 | 3968 | NO |
| BarrierFlow | 70941 | 131 | 49 | 0 | YES |

- Speedup vs Sequential: **1.0228x** (ceiling set by the DAG: **1.0228x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **6340 / 70941 = 8.9%**
- RQ2, price of legality at equal makespan: **+36 BRAM36** vs Parallel-Naive (95 illegal -> 131 legal), **-15 DSP**
- BRAM delta vs Sequential: **+19 tiles**
- Solver: `ortools` / `OPTIMAL`

## Dense (softmax) attention — N=64, d=32

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 18520 | 52 | 48 | 0 | YES |
| Parallel-Ideal | 18222 | N/A | N/A | 1972 | NO |
| Parallel-Naive | 18222 | 52 | 48 | 1972 | NO |
| Heuristic-Bank | 18222 | 136 | 48 | 256 | NO |
| Heuristic-Mirror | 18222 | 136 | 48 | 768 | NO |
| BarrierFlow | 18222 | 52 | 48 | 0 | YES |

- Speedup vs Sequential: **1.0164x** (ceiling set by the DAG: **1.0164x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **1972 / 18222 = 10.8%**
- RQ2, price of legality at equal makespan: **+0 BRAM36** vs Parallel-Naive (52 illegal -> 52 legal), **+0 DSP**
- BRAM delta vs Sequential: **+0 tiles**
- Solver: `ortools` / `OPTIMAL`

## Nyström attention — N=64, d=32, m=16

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 11029 | 112 | 96 | 0 | YES |
| Parallel-Ideal | 6898 | N/A | N/A | 864 | NO |
| Parallel-Naive | 6898 | 112 | 96 | 864 | NO |
| Heuristic-Bank | 6898 | 248 | 96 | 128 | NO |
| Heuristic-Mirror | 6898 | 232 | 96 | 320 | NO |
| BarrierFlow | 6898 | 132 | 84 | 0 | YES |

- Speedup vs Sequential: **1.5989x** (ceiling set by the DAG: **1.5989x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **864 / 6898 = 12.5%**
- RQ2, price of legality at equal makespan: **+20 BRAM36** vs Parallel-Naive (112 illegal -> 132 legal), **-12 DSP**
- BRAM delta vs Sequential: **+20 tiles**
- Solver: `ortools` / `OPTIMAL`

## Multi-query attention — 2 heads, N=64, Df=Dv=32

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 14554 | 108 | 112 | 0 | YES |
| Parallel-Ideal | 9198 | N/A | N/A | 1146 | NO |
| Parallel-Naive | 9198 | 104 | 112 | 1146 | NO |
| Heuristic-Bank | 9198 | 272 | 112 | 128 | NO |
| Heuristic-Mirror | 9198 | 264 | 112 | 512 | NO |
| BarrierFlow | 9198 | 128 | 112 | 0 | YES |

- Speedup vs Sequential: **1.5823x** (ceiling set by the DAG: **1.5823x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **1146 / 9198 = 12.5%**
- RQ2, price of legality at equal makespan: **+24 BRAM36** vs Parallel-Naive (104 illegal -> 128 legal), **+0 DSP**
- BRAM delta vs Sequential: **+20 tiles**
- Solver: `ortools` / `OPTIMAL`

## Multi-query attention — 3 heads, N=64, Df=Dv=32

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 20407 | 132 | 148 | 0 | YES |
| Parallel-Ideal | 9343 | N/A | N/A | 1290 | NO |
| Parallel-Naive | 9343 | 146 | 160 | 1290 | NO |
| Heuristic-Bank | 9343 | 384 | 160 | 260 | NO |
| Heuristic-Mirror | 9343 | 376 | 160 | 644 | NO |
| BarrierFlow | 13829 | 134 | 87 | 0 | YES |

- Speedup vs Sequential: **1.4757x** (ceiling set by the DAG: **2.1842x**)
- Efficiency vs infinite-port lower bound: **0.6756**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **1290 / 9343 = 13.8%**
- RQ2, price of legality at equal makespan: **-12 BRAM36** vs Parallel-Naive (146 illegal -> 134 legal), **-73 DSP**
- BRAM delta vs Sequential: **+2 tiles**
- Solver: `ortools` / `OPTIMAL`

## Synthetic fork-join — 2 branches, work=4096

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 3087 | 12 | 0 | 0 | YES |
| Parallel-Ideal | 2058 | N/A | N/A | 2056 | NO |
| Parallel-Naive | 2058 | 16 | 0 | 2056 | NO |
| Heuristic-Bank | 2058 | 16 | 0 | 0 | YES |
| Heuristic-Mirror | 2058 | 28 | 0 | 0 | YES |
| BarrierFlow | 2058 | 16 | 0 | 0 | YES |

- Speedup vs Sequential: **1.5000x** (ceiling set by the DAG: **1.5000x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **2056 / 2058 = 99.9%**
- RQ2, price of legality at equal makespan: **+0 BRAM36** vs Parallel-Naive (16 illegal -> 16 legal), **+0 DSP**
- BRAM delta vs Sequential: **+4 tiles**
- Solver: `ortools` / `OPTIMAL`

## Synthetic fork-join — 3 branches, work=4096

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 5145 | 20 | 0 | 0 | YES |
| Parallel-Ideal | 3087 | N/A | N/A | 3084 | NO |
| Parallel-Naive | 3087 | 24 | 0 | 3084 | NO |
| Heuristic-Bank | 3087 | 28 | 0 | 1024 | NO |
| Heuristic-Mirror | 3087 | 36 | 0 | 1024 | NO |
| BarrierFlow | 3087 | 24 | 0 | 0 | YES |

- Speedup vs Sequential: **1.6667x** (ceiling set by the DAG: **1.6667x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **3084 / 3087 = 99.9%**
- RQ2, price of legality at equal makespan: **+0 BRAM36** vs Parallel-Naive (24 illegal -> 24 legal), **+0 DSP**
- BRAM delta vs Sequential: **+4 tiles**
- Solver: `ortools` / `OPTIMAL`

## Synthetic fork-join — 4 branches, work=4096

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 7203 | 24 | 0 | 0 | YES |
| Parallel-Ideal | 4116 | N/A | N/A | 4112 | NO |
| Parallel-Naive | 4116 | 32 | 0 | 4112 | NO |
| Heuristic-Bank | 4116 | 36 | 0 | 1024 | NO |
| Heuristic-Mirror | 4116 | 44 | 0 | 1024 | NO |
| BarrierFlow | 4116 | 28 | 0 | 0 | YES |

- Speedup vs Sequential: **1.7500x** (ceiling set by the DAG: **1.7500x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **4112 / 4116 = 99.9%**
- RQ2, price of legality at equal makespan: **-4 BRAM36** vs Parallel-Naive (32 illegal -> 28 legal), **+0 DSP**
- BRAM delta vs Sequential: **+4 tiles**
- Solver: `ortools` / `OPTIMAL`

## Synthetic fork-join — 2 branches, work=8192

| Baseline | Makespan | BRAM36 | DSP | Illegal cycles | Feasible |
|---|---:|---:|---:|---:|:---:|
| Sequential | 6159 | 24 | 0 | 0 | YES |
| Parallel-Ideal | 4106 | N/A | N/A | 4104 | NO |
| Parallel-Naive | 4106 | 32 | 0 | 4104 | NO |
| Heuristic-Bank | 4106 | 32 | 0 | 0 | YES |
| Heuristic-Mirror | 4106 | 56 | 0 | 0 | YES |
| BarrierFlow | 4106 | 24 | 0 | 0 | YES |

- Speedup vs Sequential: **1.5000x** (ceiling set by the DAG: **1.5000x**)
- Efficiency vs infinite-port lower bound: **1.0000**
- RQ1, illegal cycles in the DAG-legal parallel schedule: **4104 / 4106 = 100.0%**
- RQ2, price of legality at equal makespan: **-8 BRAM36** vs Parallel-Naive (32 illegal -> 24 legal), **+0 DSP**
- BRAM delta vs Sequential: **+0 tiles**
- Solver: `ortools` / `OPTIMAL`

## Ablations

```
RQ3 -- lifetime aliasing at a fixed schedule
  pool words, distinct buffers : 45376
  pool words, BarrierFlow alias: 28800
  words recovered              : 16576 (36.5%)
  BRAM36 tiles recovered       : 16 (116 -> 100)

RQ4 -- joint vs staged optimisation
  point           makespan   BRAM   DSP  feasible
  Compute-only       73740     34    14       YES
  Memory-only         9198    128   112       YES
  Joint               9198    128   112       YES
```

## Streaming / FIFO conversion (§14)

| Workload | FIFOs | Makespan (materialized → streamed) | BRAM36 (materialized → streamed) | Verified |
|---|---:|---|---|:---:|
| synthetic_2br | 2 | 2,058 → **1,034** | 16 → **8** | YES |
| synthetic_3br | 4 | 3,087 → **1,039** | 24 → **12** | YES |
| synthetic_4br | 6 | 4,116 → **1,044** | 28 → **12** | YES |
| dense_64_32 | 2 | 18,222 → **18,089** | 52 → **49** | YES |
| linear_128_64_64 | 0 | 70,941 (materialized kept) | 131 | — |
| multiquery_h2 | 6 | 9,198 → **8,937** | 128 → **114** | YES |

## Copy-after-produce replication (§13.1)

| Copies of `SV` | Makespan | BRAM36 | DSP | Copy latency (cycles) |
|---:|---:|---:|---:|---|
| 1 | 9,343 | 184 | 160 | — |
| 2 | 9,408 | 208 | 160 | copy_SV_1=65 |
| 3 | 9,408 | 216 | 160 | copy_SV_1=65, copy_SV_2=65 |

## Optimality gap vs exhaustive enumeration

| Branches | Work | Ops | Heuristic | Exhaustive optimum | Gap | Space exhausted |
|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 16 | 3 | 18 | 18 | 1.0000 | YES |
| 2 | 24 | 3 | 22 | 22 | 1.0000 | YES |
| 2 | 32 | 3 | 26 | 26 | 1.0000 | YES |
| 3 | 12 | 5 | 24 | 24 | 1.0000 | YES |
| 3 | 16 | 5 | 27 | 27 | 1.0000 | YES |
| 4 | 12 | 7 | 32 | 32 | 1.0000 | YES |
