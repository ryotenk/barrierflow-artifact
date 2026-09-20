# Stage-1 probe results

Part `xc7a100tcsg324-1`, 10 ns target, `ram_t2p` binding on every array.

| v | what | BRAM_18K | banks | loop | II | target II | trip | est ns |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 1 | 1 read/cycle, local BRAM (control) | 8 | 1 | MAIN | 1 | 1 | 1024 | 6.514 |
| 2 | 2 reads/cycle, local BRAM | 8 | 1 | MAIN | 1 | 1 | 1024 | 6.514 |
| 3 | 3 reads/cycle, local BRAM (disjoint thirds) | 6 | 3 | MAIN | 1 | 1 | 1024 | 6.768 |
| 4 | 3 reads/cycle + cyclic factor=4 (naive partition) | 8 | 4 | MAIN | 2 | 1 | 1024 | 6.514 |
| 5 | 3 reads/cycle + cyclic factor=3 (correct partition) | 6 | 3 | MAIN | 1 | 1 | 1024 | 6.768 |
| 6 | 3 reads/cycle, array is a top-level argument | 0 | - | MAIN | 2 | 1 | 1024 | 5.92 |
| 7 | 3 concurrent dataflow processes, argument array | - | - | **REFUSED / no report** | - | - | - | - |
| 8 | 3 concurrent dataflow processes, local array | - | - | **REFUSED / no report** | - | - | - | - |
| 9 | transposed read, pitch 64, cyclic factor=4 | 8 | 4 | OUTER_INNER | 2 | 1 | 1024 | 6.514 |
| 10 | transposed read, pitch 65 (padded), cyclic factor=4 | 16 | 4 | OUTER_INNER | 1 | 1 | 1024 | 7.159 |
| 11 | row-major read, pitch 64, cyclic factor=4 (control) | 8 | 4 | OUTER_INNER | 1 | 1 | 1024 | 6.514 |
| 12 | MIXED orders, pitch 64, no partition  <-- CORE PROBE | 12 | 3 | OUTER_INNER | 1 | 1 | 2048 | 6.569 |
| 13 | MIXED orders, pitch 64, cyclic factor=4 | 8 | 4 | OUTER_INNER | 2 | 1 | 2048 | 6.514 |
| 14 | MIXED orders, pitch 65 (padded), cyclic factor=4 | 16 | 4 | OUTER_INNER | 1 | 1 | 2048 | 7.281 |
| 15 | 3 dataflow processes + STABLE pragma (escape hatch) | - | - | **REFUSED / no report** | - | - | - | - |

## Memory instances (what HLS actually built)

**v1** -- 1 read/cycle, local BRAM (control)

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| A_U | A_RAM_T2P_BRAM_1R1W | 8 | 3072 | 32 | 1 |

**v2** -- 2 reads/cycle, local BRAM

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| A_U | A_RAM_T2P_BRAM_1R1W | 8 | 3072 | 32 | 1 |

**v3** -- 3 reads/cycle, local BRAM (disjoint thirds)

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| A_U | A_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| A_1_U | A_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| A_2_U | A_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |

**v4** -- 3 reads/cycle + cyclic factor=4 (naive partition)

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| A_U | A_RAM_T2P_BRAM_1R1W | 2 | 768 | 32 | 1 |
| A_1_U | A_RAM_T2P_BRAM_1R1W | 2 | 768 | 32 | 1 |
| A_2_U | A_RAM_T2P_BRAM_1R1W | 2 | 768 | 32 | 1 |
| A_3_U | A_RAM_T2P_BRAM_1R1W | 2 | 768 | 32 | 1 |

**v5** -- 3 reads/cycle + cyclic factor=3 (correct partition)

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| A_U | A_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| A_1_U | A_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| A_2_U | A_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |

**v9** -- transposed read, pitch 64, cyclic factor=4

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| B_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_1_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_2_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_3_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |

**v10** -- transposed read, pitch 65 (padded), cyclic factor=4

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| B_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |
| B_1_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |
| B_2_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |
| B_3_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |

**v11** -- row-major read, pitch 64, cyclic factor=4 (control)

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| B_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_1_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_2_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_3_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |

**v12** -- MIXED orders, pitch 64, no partition  <-- CORE PROBE

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| B_U | B_RAM_T2P_BRAM_1R1W | 4 | 1366 | 32 | 1 |
| B_1_U | B_RAM_T2P_BRAM_1R1W | 4 | 1366 | 32 | 1 |
| B_2_U | B_RAM_T2P_BRAM_1R1W | 4 | 1366 | 32 | 1 |

**v13** -- MIXED orders, pitch 64, cyclic factor=4

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| B_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_1_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_2_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |
| B_3_U | B_RAM_T2P_BRAM_1R1W | 2 | 1024 | 32 | 1 |

**v14** -- MIXED orders, pitch 65 (padded), cyclic factor=4

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| B_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |
| B_1_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |
| B_2_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |
| B_3_U | B_RAM_T2P_BRAM_1R1W | 4 | 1040 | 32 | 1 |


## Scheduling / transform messages

**v1** -- 1 read/cycle, local BRAM (control)

_none matched_

**v2** -- 2 reads/cycle, local BRAM

_none matched_

**v3** -- 3 reads/cycle, local BRAM (disjoint thirds)

_none matched_

**v4** -- 3 reads/cycle + cyclic factor=4 (naive partition)

- `WARNING: [HLS 200-885] The II Violation in module 'probe_Pipeline_MAIN' (loop 'MAIN'): Unable to schedule 'load' operation 32 bit ('A_load_1', probe_shared_read.cpp:77) on array 'A' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'A'.`

**v5** -- 3 reads/cycle + cyclic factor=3 (correct partition)

_none matched_

**v6** -- 3 reads/cycle, array is a top-level argument

- `WARNING: [HLS 200-885] The II Violation in module 'probe_Pipeline_MAIN' (loop 'MAIN'): Unable to schedule 'load' operation 32 bit ('A_load_1', probe_shared_read.cpp:77) on array 'A' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'A'.`

**v7** -- 3 concurrent dataflow processes, argument array

- `ERROR: [HLS 200-779] Non-shared array 'A' failed dataflow checking: it can only have a single reader and a single writer.`
- `ERROR: [HLS 200-70] Pre-synthesis failed.`

**v8** -- 3 concurrent dataflow processes, local array

- `ERROR: [HLS 200-779] Non-shared array 'A' (probe_shared_read.cpp:151) failed dataflow checking: it can only have a single reader and a single writer.`
- `ERROR: [HLS 200-70] Pre-synthesis failed.`

**v9** -- transposed read, pitch 64, cyclic factor=4

- `INFO: [XFORM 203-11] Balancing expressions in function 'probe' (probe_shared_read.cpp:188:3)...3 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OUTER' (probe_shared_read.cpp:214:3) in function 'probe'.`
- `WARNING: [HLS 200-885] The II Violation in module 'probe_Pipeline_OUTER_INNER' (loop 'OUTER_INNER'): Unable to schedule 'load' operation 32 bit ('B_load_1', probe_shared_read.cpp:219) on array 'B' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'B'.`

**v10** -- transposed read, pitch 65 (padded), cyclic factor=4

- `INFO: [XFORM 203-11] Balancing expressions in function 'probe' (probe_shared_read.cpp:188:3)...3 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OUTER' (probe_shared_read.cpp:214:3) in function 'probe'.`

**v11** -- row-major read, pitch 64, cyclic factor=4 (control)

- `INFO: [XFORM 203-11] Balancing expressions in function 'probe' (probe_shared_read.cpp:188:3)...3 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OUTER' (probe_shared_read.cpp:202:3) in function 'probe'.`

**v12** -- MIXED orders, pitch 64, no partition  <-- CORE PROBE

- `INFO: [XFORM 203-11] Balancing expressions in function 'probe' (probe_shared_read.cpp:267:3)...3 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OUTER' (probe_shared_read.cpp:281:3) in function 'probe'.`

**v13** -- MIXED orders, pitch 64, cyclic factor=4

- `INFO: [XFORM 203-11] Balancing expressions in function 'probe' (probe_shared_read.cpp:267:3)...3 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OUTER' (probe_shared_read.cpp:281:3) in function 'probe'.`
- `WARNING: [HLS 200-885] The II Violation in module 'probe_Pipeline_OUTER_INNER' (loop 'OUTER_INNER'): Unable to schedule 'load' operation 32 bit ('B_load_1', probe_shared_read.cpp:287) on array 'B' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'B'.`

**v14** -- MIXED orders, pitch 65 (padded), cyclic factor=4

- `INFO: [XFORM 203-11] Balancing expressions in function 'probe' (probe_shared_read.cpp:267:3)...3 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OUTER' (probe_shared_read.cpp:281:3) in function 'probe'.`

**v15** -- 3 dataflow processes + STABLE pragma (escape hatch)

- `ERROR: [HLS 200-779] Non-shared array 'A' failed dataflow checking: it can only have a single reader and a single writer.`
- `ERROR: [HLS 200-70] Pre-synthesis failed.`

