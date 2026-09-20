# Stage-2 results -- linear attention vs Vitis HLS

N=128, Df=Dv=64, `ap_fixed<32,16>`, `xc7a100tcsg324-1`, 10 ns target.

Only **BRAM** and **port-legality** are comparable against BarrierFlow (HLS_BASELINE.md s4). LUT/DSP are listed to detect BRAM->LUTRAM migration, not as a comparison.

| v | variant | BRAM18 | BRAM36 | banks | words | latency | II notes | LUT* | DSP* |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 1 | A0  monolithic, local copies, NO pragmas | 178 | 89 | 133 | 37120 | 545113 | II violation | 23403 | 260 |
| 2 | A1  monolithic, local copies, pipeline | 75 | 38 | 8 | 37184 | 1073364 | clean | 5287 | 8 |
| 3 | A2  + array_partition cyclic factor=4 dim=2 | 75 | 38 | 20 | 37184 | 1110345 | clean | 5358 | 8 |
| 4 | A3  + array_partition complete dim=2 (Xilinx idiom) | 275 | 138 | 260 | 37184 | 1114441 | clean | 15238 | 8 |
| 5 | A4  + complete dim=2 + unroll 8 | 467 | 234 | 260 | 37184 | 37181 | clean | 214235 | 516 |
| 6 | A5  kv/ksum fused by hand, pipeline | 75 | 38 | 8 | 37184 | 1073364 | clean | 5208 | 8 |
| 7 | A6  kv/ksum fused + complete dim=2 | 275 | 138 | 260 | 37184 | 1114441 | clean | 14300 | 8 |
| 8 | B1  inputs as interfaces, pipeline | 27 | 14 | 5 | 12608 | 1065166 | clean | 4674 | 8 |
| 9 | B2  inputs as interfaces + complete dim=2 | 83 | 42 | 68 | 12608 | 1106244 | clean | 10282 | 8 |
| 10 | C1  DATAFLOW, Kp and Qp shared  <-- expect 200-779 | – | – | – | – | – | **200-779 refusal** | – | – |
| 11 | C2  DATAFLOW, Kp and Qp duplicated by hand | 211 | 106 | 10 | 53568 | 1064986 | clean | 5341 | 16 |
| 12 | D1  flat pool layout, pipeline | 75 | 38 | 8 | 37184 | 1073364 | clean | 4929 | 8 |
| 13 | A7  16 LANES: tailored cyclic-16 + unroll 16 | 659 | 330 | 68 | 37184 | 37085 | clean | 25605 | 516 |
| 14 | C3  16 LANES + dataflow + duplication  <-- head-to-head | 355 | 178 | 100 | 53568 | 49185 | II violation | 19686 | 264 |
| — | **BarrierFlow** (measured, post-route, memory only) | 66 | **33** | – | 28928 | 70941 (modelled) | legal by construction | 3677* | – |

## Footprint decomposition

| | 32-bit words |
|---|---:|
| every tensor allocated separately (no lifetime aliasing) | 45248 |
| BarrierFlow pools (7 tensors aliased into pool_0, plus inv) | 28928 |
| smallest comparable HLS variant (v1), internal arrays + `out` | 45312 |

The HLS/BarrierFlow ratio of **1.57x** is lifetime aliasing, not port contention: HLS never overlays two tensors in one memory. `out` is a port in HLS but sits in BarrierFlow's pool_0, so its 8192 words are added to make the tensor sets match. Variants 8 and 9 leave Kp/V/Qp outside as interfaces and are not footprint-comparable.


## Memory instances per variant

**v1** — A0  monolithic, local copies, NO pragmas

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| Qp_l_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_64_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_65_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_66_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_67_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_68_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_69_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_70_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_71_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_72_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_73_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_74_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_75_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_76_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_77_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_78_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_79_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_80_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_81_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_82_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_83_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_84_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_85_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_86_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_87_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_88_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_89_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_90_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_91_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_92_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_93_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_94_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_95_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_96_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_97_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_98_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_99_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_100_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_101_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_102_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_103_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_104_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_105_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_106_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_107_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_108_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_109_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_110_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_111_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_112_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_113_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_114_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_115_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_116_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_117_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_118_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_119_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_120_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_121_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_122_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_123_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_124_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_125_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_126_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| den_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_4_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_5_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_6_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_7_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_8_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_9_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_10_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_11_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_12_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_13_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_14_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_15_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_16_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_17_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_18_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_19_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_20_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_21_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_22_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_23_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_24_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_25_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_26_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_27_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_28_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_29_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_30_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_31_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_32_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_33_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_34_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_35_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_36_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_37_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_38_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_39_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_40_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_41_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_42_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_43_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_44_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_45_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_46_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_47_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_48_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_49_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_50_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_51_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_52_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_53_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_54_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_55_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_56_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_57_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_58_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_59_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_60_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_61_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_62_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_63_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| num_U | num_RAM_1WNR_AUTO_1R1W | 16 | 8192 | 32 | 1 |

**v2** — A1  monolithic, local copies, pipeline

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| Qp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| num_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 8 | 4096 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v3** — A2  + array_partition cyclic factor=4 dim=2

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Kp_l_4_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Kp_l_5_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Kp_l_6_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| V_l_1_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| V_l_2_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| V_l_3_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Qp_l_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Qp_l_1_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Qp_l_2_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| Qp_l_3_U | Kp_l_RAM_AUTO_1R1W | 4 | 2048 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 2 | 1024 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 2 | 1024 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 2 | 1024 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 2 | 1024 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v4** — A3  + array_partition complete dim=2 (Xilinx idiom)

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_64_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_65_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_66_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_67_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_68_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_69_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_70_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_71_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_72_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_73_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_74_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_75_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_76_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_77_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_78_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_79_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_80_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_81_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_82_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_83_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_84_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_85_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_86_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_87_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_88_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_89_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_90_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_91_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_92_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_93_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_94_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_95_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_96_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_97_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_98_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_99_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_100_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_101_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_102_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_103_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_104_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_105_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_106_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_107_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_108_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_109_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_110_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_111_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_112_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_113_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_114_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_115_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_116_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_117_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_118_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_119_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_120_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_121_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_122_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_123_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_124_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_125_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_126_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_1_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_2_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_3_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_4_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_5_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_6_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_7_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_8_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_9_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_10_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_11_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_12_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_13_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_14_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_15_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_16_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_17_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_18_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_19_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_20_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_21_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_22_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_23_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_24_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_25_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_26_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_27_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_28_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_29_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_30_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_31_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_32_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_33_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_34_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_35_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_36_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_37_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_38_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_39_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_40_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_41_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_42_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_43_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_44_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_45_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_46_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_47_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_48_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_49_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_50_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_51_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_52_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_53_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_54_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_55_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_56_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_57_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_58_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_59_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_60_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_61_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_62_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_63_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_1_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_2_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_3_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_4_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_5_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_6_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_7_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_8_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_9_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_10_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_11_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_12_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_13_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_14_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_15_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_16_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_17_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_18_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_19_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_20_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_21_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_22_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_23_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_24_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_25_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_26_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_27_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_28_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_29_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_30_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_31_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_32_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_33_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_34_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_35_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_36_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_37_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_38_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_39_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_40_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_41_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_42_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_43_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_44_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_45_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_46_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_47_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_48_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_49_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_50_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_51_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_52_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_53_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_54_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_55_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_56_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_57_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_58_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_59_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_60_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_61_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_62_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_63_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| den_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_4_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_5_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_6_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_7_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_8_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_9_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_10_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_11_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_12_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_13_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_14_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_15_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_16_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_17_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_18_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_19_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_20_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_21_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_22_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_23_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_24_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_25_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_26_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_27_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_28_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_29_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_30_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_31_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_32_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_33_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_34_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_35_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_36_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_37_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_38_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_39_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_40_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_41_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_42_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_43_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_44_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_45_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_46_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_47_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_48_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_49_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_50_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_51_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_52_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_53_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_54_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_55_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_56_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_57_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_58_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_59_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_60_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_61_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_62_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_63_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| sK_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |

**v5** — A4  + complete dim=2 + unroll 8

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_1_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_2_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_3_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_4_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_5_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_6_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_7_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_8_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_9_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_10_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_11_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_12_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_13_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_14_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_15_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_16_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_17_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_18_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_19_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_20_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_21_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_22_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_23_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_24_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_25_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_26_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_27_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_28_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_29_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_30_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_31_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_32_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_33_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_34_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_35_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_36_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_37_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_38_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_39_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_40_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_41_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_42_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_43_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_44_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_45_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_46_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_47_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_48_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_49_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_50_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_51_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_52_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_53_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_54_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_55_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_56_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_57_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_58_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_59_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_60_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_61_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_62_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Kp_l_63_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_1_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_2_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_3_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_4_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_5_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_6_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_7_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_8_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_9_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_10_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_11_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_12_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_13_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_14_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_15_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_16_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_17_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_18_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_19_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_20_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_21_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_22_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_23_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_24_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_25_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_26_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_27_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_28_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_29_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_30_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_31_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_32_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_33_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_34_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_35_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_36_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_37_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_38_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_39_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_40_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_41_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_42_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_43_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_44_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_45_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_46_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_47_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_48_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_49_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_50_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_51_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_52_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_53_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_54_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_55_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_56_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_57_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_58_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_59_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_60_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_61_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_62_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| V_l_63_U | Kp_l_RAM_AUTO_1R1W | 2 | 128 | 32 | 1 |
| Qp_l_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_1_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_2_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_3_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_4_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_5_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_6_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_7_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_8_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_9_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_10_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_11_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_12_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_13_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_14_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_15_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_16_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_17_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_18_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_19_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_20_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_21_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_22_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_23_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_24_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_25_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_26_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_27_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_28_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_29_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_30_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_31_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_32_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_33_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_34_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_35_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_36_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_37_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_38_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_39_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_40_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_41_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_42_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_43_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_44_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_45_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_46_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_47_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_48_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_49_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_50_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_51_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_52_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_53_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_54_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_55_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_56_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_57_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_58_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_59_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_60_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_61_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_62_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_63_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| den_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | Qp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_4_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_5_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_6_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_7_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_8_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_9_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_10_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_11_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_12_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_13_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_14_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_15_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_16_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_17_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_18_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_19_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_20_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_21_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_22_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_23_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_24_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_25_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_26_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_27_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_28_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_29_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_30_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_31_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_32_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_33_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_34_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_35_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_36_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_37_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_38_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_39_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_40_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_41_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_42_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_43_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_44_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_45_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_46_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_47_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_48_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_49_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_50_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_51_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_52_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_53_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_54_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_55_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_56_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_57_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_58_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_59_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_60_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_61_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_62_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| SV_63_U | SV_RAM_AUTO_1R1W | 2 | 64 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v6** — A5  kv/ksum fused by hand, pipeline

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| Qp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| num_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 8 | 4096 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v7** — A6  kv/ksum fused + complete dim=2

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_64_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_65_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_66_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_67_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_68_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_69_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_70_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_71_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_72_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_73_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_74_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_75_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_76_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_77_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_78_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_79_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_80_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_81_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_82_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_83_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_84_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_85_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_86_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_87_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_88_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_89_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_90_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_91_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_92_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_93_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_94_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_95_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_96_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_97_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_98_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_99_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_100_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_101_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_102_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_103_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_104_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_105_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_106_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_107_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_108_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_109_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_110_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_111_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_112_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_113_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_114_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_115_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_116_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_117_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_118_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_119_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_120_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_121_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_122_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_123_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_124_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_125_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Kp_l_126_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_1_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_2_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_3_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_4_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_5_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_6_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_7_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_8_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_9_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_10_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_11_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_12_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_13_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_14_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_15_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_16_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_17_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_18_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_19_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_20_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_21_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_22_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_23_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_24_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_25_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_26_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_27_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_28_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_29_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_30_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_31_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_32_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_33_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_34_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_35_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_36_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_37_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_38_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_39_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_40_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_41_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_42_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_43_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_44_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_45_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_46_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_47_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_48_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_49_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_50_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_51_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_52_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_53_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_54_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_55_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_56_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_57_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_58_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_59_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_60_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_61_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_62_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| V_l_63_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_1_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_2_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_3_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_4_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_5_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_6_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_7_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_8_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_9_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_10_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_11_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_12_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_13_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_14_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_15_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_16_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_17_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_18_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_19_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_20_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_21_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_22_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_23_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_24_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_25_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_26_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_27_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_28_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_29_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_30_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_31_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_32_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_33_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_34_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_35_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_36_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_37_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_38_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_39_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_40_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_41_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_42_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_43_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_44_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_45_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_46_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_47_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_48_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_49_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_50_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_51_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_52_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_53_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_54_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_55_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_56_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_57_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_58_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_59_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_60_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_61_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_62_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| Qp_l_63_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| den_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | Kp_l_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_4_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_5_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_6_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_7_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_8_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_9_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_10_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_11_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_12_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_13_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_14_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_15_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_16_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_17_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_18_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_19_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_20_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_21_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_22_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_23_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_24_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_25_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_26_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_27_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_28_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_29_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_30_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_31_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_32_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_33_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_34_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_35_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_36_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_37_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_38_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_39_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_40_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_41_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_42_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_43_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_44_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_45_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_46_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_47_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_48_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_49_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_50_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_51_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_52_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_53_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_54_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_55_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_56_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_57_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_58_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_59_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_60_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_61_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_62_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_63_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| sK_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |

**v8** — B1  inputs as interfaces, pipeline

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| SV_U | SV_RAM_AUTO_1R1W | 8 | 4096 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v9** — B2  inputs as interfaces + complete dim=2

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| SV_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_4_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_5_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_6_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_7_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_8_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_9_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_10_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_11_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_12_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_13_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_14_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_15_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_16_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_17_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_18_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_19_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_20_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_21_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_22_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_23_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_24_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_25_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_26_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_27_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_28_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_29_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_30_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_31_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_32_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_33_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_34_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_35_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_36_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_37_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_38_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_39_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_40_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_41_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_42_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_43_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_44_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_45_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_46_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_47_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_48_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_49_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_50_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_51_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_52_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_53_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_54_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_55_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_56_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_57_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_58_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_59_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_60_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_61_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_62_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| SV_63_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| sK_U | SV_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |

**v11** — C2  DATAFLOW, Kp and Qp duplicated by hand

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_a_U | Kp_a_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| Kp_b_U | Kp_a_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| V_l_U | Kp_a_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| Qp_a_U | Kp_a_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| Qp_b_U | Kp_a_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| num_U | Kp_a_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 16 | 4096 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v12** — D1  flat pool layout, pipeline

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| V_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| Qp_l_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| num_U | Kp_l_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 8 | 4096 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v13** — A7  16 LANES: tailored cyclic-16 + unroll 16

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_l_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_1_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_2_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_3_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_4_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_5_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_6_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_7_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_8_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_9_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_10_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_11_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_12_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_13_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_14_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Kp_l_15_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_1_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_2_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_3_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_4_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_5_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_6_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_7_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_8_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_9_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_10_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_11_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_12_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_13_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_14_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| V_l_15_U | Kp_l_RAM_1WNR_AUTO_1R1W | 14 | 512 | 32 | 1 |
| Qp_l_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_1_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_2_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_3_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_4_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_5_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_6_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_7_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_8_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_9_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_10_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_11_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_12_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_13_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_14_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| Qp_l_15_U | Qp_l_RAM_1WNR_AUTO_1R1W | 6 | 512 | 32 | 1 |
| SV_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_1_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_2_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_3_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_4_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_5_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_6_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_7_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_8_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_9_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_10_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_11_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_12_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_13_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_14_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| SV_15_U | SV_RAM_1WNR_AUTO_1R1W | 6 | 256 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 16 | 8192 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |

**v14** — C3  16 LANES + dataflow + duplication  <-- head-to-head

| memory | module | BRAM_18K | words | bits | banks |
|---|---|---:|---:|---:|---:|
| Kp_a_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_1_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_2_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_3_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_4_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_5_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_6_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_7_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_8_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_9_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_10_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_11_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_12_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_13_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_14_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_a_15_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_1_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_2_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_3_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_4_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_5_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_6_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_7_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_8_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_9_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_10_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_11_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_12_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_13_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_14_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| V_l_15_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_1_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_2_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_3_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_4_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_5_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_6_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_7_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_8_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_9_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_10_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_11_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_12_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_13_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_14_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Qp_a_15_U | Kp_a_RAM_AUTO_1R1W | 4 | 512 | 32 | 1 |
| Kp_b_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_1_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_2_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_3_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_4_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_5_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_6_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_7_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_8_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_9_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_10_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_11_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_12_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_13_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_14_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Kp_b_15_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_1_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_2_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_3_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_4_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_5_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_6_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_7_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_8_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_9_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_10_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_11_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_12_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_13_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_14_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| Qp_b_15_U | Kp_b_RAM_AUTO_1R1W | 2 | 512 | 32 | 1 |
| SV_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_1_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_2_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_3_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_4_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_5_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_6_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_7_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_8_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_9_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_10_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_11_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_12_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_13_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_14_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| SV_15_U | SV_RAM_AUTO_1R1W | 4 | 256 | 32 | 1 |
| den_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| inv_U | den_RAM_AUTO_1R1W | 1 | 128 | 32 | 1 |
| num_U | num_RAM_AUTO_1R1W | 32 | 8192 | 32 | 1 |
| sK_U | sK_RAM_AUTO_1R1W | 1 | 64 | 32 | 1 |


## All loops, per variant

**v1** — A0  monolithic, local copies, NO pragmas

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N | 136 | 136 | 10 | 1 | 1 | 128 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8195 | 8195 | 5 | 1 | 1 | 8192 |
| KV_D_KV_V_KV_N | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V | 8201 | 8201 | 11 | 1 | 1 | 8192 |
| OT_N | 4099 | 4099 | 36 | 32 | 1 | 128 |

**v2** — A1  monolithic, local copies, pipeline

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N_DN_D | 8197 | 8197 | 7 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8195 | 8195 | 5 | 1 | 1 | 8192 |
| KV_D_KV_V_KV_N | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V_NM_D | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v3** — A2  + array_partition cyclic factor=4 dim=2

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| KV_D | 561280 | 561280 | 8770 | - | - | 64 |
| KV_V | 8768 | 8768 | 137 | - | - | 64 |
| DN_N_DN_D | 8196 | 8196 | 6 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| KV_N | 132 | 132 | 5 | 1 | 1 | 128 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V_NM_D | 524292 | 524292 | 6 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v4** — A3  + array_partition complete dim=2 (Xilinx idiom)

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| KV_D | 565376 | 565376 | 8834 | - | - | 64 |
| KV_V | 8832 | 8832 | 138 | - | - | 64 |
| DN_N_DN_D | 8196 | 8196 | 6 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| KV_N | 132 | 132 | 5 | 1 | 1 | 128 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V_NM_D | 524292 | 524292 | 6 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v5** — A4  + complete dim=2 + unroll 8

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N_DN_D | 8196 | 8196 | 6 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v6** — A5  kv/ksum fused by hand, pipeline

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N_DN_D | 8197 | 8197 | 7 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KVS_D_KVS_V_KVS_N | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V_NM_D | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v7** — A6  kv/ksum fused + complete dim=2

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| KVS_D | 565376 | 565376 | 8834 | - | - | 64 |
| KVS_V | 8832 | 8832 | 138 | - | - | 64 |
| DN_N_DN_D | 8196 | 8196 | 6 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KVS_N | 132 | 132 | 5 | 1 | 1 | 128 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V_NM_D | 524292 | 524292 | 6 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v8** — B1  inputs as interfaces, pipeline

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N_DN_D | 8197 | 8197 | 7 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8195 | 8195 | 5 | 1 | 1 | 8192 |
| KV_D_KV_V_KV_N | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| NM_N_NM_V_NM_D | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v9** — B2  inputs as interfaces + complete dim=2

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| KV_D | 565376 | 565376 | 8834 | - | - | 64 |
| KV_V | 8832 | 8832 | 138 | - | - | 64 |
| DN_N_DN_D | 8196 | 8196 | 6 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| KV_N | 132 | 132 | 5 | 1 | 1 | 128 |
| NM_N_NM_V_NM_D | 524292 | 524292 | 6 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v12** — D1  flat pool layout, pipeline

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N_DN_D | 8197 | 8197 | 7 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8195 | 8195 | 5 | 1 | 1 | 8192 |
| KV_D_KV_V_KV_N | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| LDF_N_LDF_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| NM_N_NM_V_NM_D | 524293 | 524293 | 7 | 1 | 1 | 524288 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |

**v13** — A7  16 LANES: tailored cyclic-16 + unroll 16

| loop | lat min | lat max | iter lat | II achieved | II target | trip |
|---|---:|---:|---:|---:|---:|---:|
| DN_N_DN_D | 8196 | 8196 | 6 | 1 | 1 | 8192 |
| IV_N | 167 | 167 | 41 | 1 | 1 | 128 |
| KS_D_KS_N | 8195 | 8195 | 5 | 1 | 1 | 8192 |
| LD_N_LD_D | 8194 | 8194 | 4 | 1 | 1 | 8192 |
| OT_N_OT_V | 8197 | 8197 | 7 | 1 | 1 | 8192 |


## Scheduling / transform messages

**v1** — A0  monolithic, local copies, NO pragmas

- `INFO: [XFORM 203-11] Balancing expressions in function 'linear_attention' (linear_attention.cpp:35:5)...126 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_V' (linear_attention.cpp:37:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'load' operation 32 bit ('num_load_16', linear_attention.cpp:170->linear_attention.cpp:266) on array 'num' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'num'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'load' operation 32 bit ('num_load_33', linear_attention.cpp:170->linear_attention.cpp:266) on array 'num' due to limited memory ports (II = 2). Please consider using a memory core with more ports or partitioning the array 'num'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'load' operation 32 bit ('num_load_50', linear_attention.cpp:170->linear_attention.cpp:266) on array 'num' due to limited memory ports (II = 3). Please consider using a memory core with more ports or partitioning the array 'num'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'store' operation 0 bit ('out_r_addr_7_write_ln170', linear_attention.cpp:170->linear_attention.cpp:266) of variable 'trunc_ln170_7', linear_attention.cpp:170->linear_attention.cpp:266 on array 'out_r' due to limited memory ports (II = 4). Please consider using a memory core with more ports or partitioning the array 'out_r'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'store' operation 0 bit ('out_r_addr_37_write_ln170', linear_attention.cpp:170->linear_attention.cpp:266) of variable 'trunc_ln170_36', linear_attention.cpp:170->linear_attention.cpp:266 on array 'out_r' due to limited memory ports (II = 19). Please consider using a memory core with more ports or partitioning the array 'out_r'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'store' operation 0 bit ('out_r_addr_53_write_ln170', linear_attention.cpp:170->linear_attention.cpp:266) of variable 'trunc_ln170_52', linear_attention.cpp:170->linear_attention.cpp:266 on array 'out_r' due to limited memory ports (II = 27). Please consider using a memory core with more ports or partitioning the array 'out_r'.`
- `WARNING: [HLS 200-885] The II Violation in module 'linear_attention_Pipeline_OT_N' (loop 'OT_N'): Unable to schedule 'store' operation 0 bit ('out_r_addr_61_write_ln170', linear_attention.cpp:170->linear_attention.cpp:266) of variable 'trunc_ln170_60', linear_attention.cpp:170->linear_attention.cpp:266 on array 'out_r' due to limited memory ports (II = 31). Please consider using a memory core with more ports or partitioning the array 'out_r'.`

**v2** — A1  monolithic, local copies, pipeline

- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_V' (linear_attention.cpp:37:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v3** — A2  + array_partition cyclic factor=4 dim=2

- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `WARNING: [HLS 200-960] Cannot flatten loop 'KV_V' (linear_attention.cpp:37:5) in function 'linear_attention' the outer loop is not a perfect loop because there is nontrivial logic before entering the inner loop.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v4** — A3  + array_partition complete dim=2 (Xilinx idiom)

- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `WARNING: [HLS 200-960] Cannot flatten loop 'KV_V' (linear_attention.cpp:37:5) in function 'linear_attention' the outer loop is not a perfect loop because there is nontrivial logic before entering the inner loop.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v5** — A4  + complete dim=2 + unroll 8

- `INFO: [XFORM 203-11] Balancing expressions in function 'op_num' (linear_attention.cpp:105:5)...63 expression(s) balanced.`
- `INFO: [XFORM 203-11] Balancing expressions in function 'op_kv' (linear_attention.cpp:35:5)...253 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'op_num'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'op_kv'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v6** — A5  kv/ksum fused by hand, pipeline

- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KVS_V' (linear_attention.cpp:83:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KVS_D' (linear_attention.cpp:80:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v7** — A6  kv/ksum fused + complete dim=2

- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `WARNING: [HLS 200-960] Cannot flatten loop 'KVS_V' (linear_attention.cpp:83:5) in function 'linear_attention' the outer loop is not a perfect loop because there is nontrivial logic before entering the inner loop.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v8** — B1  inputs as interfaces, pipeline

- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_V' (linear_attention.cpp:37:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v9** — B2  inputs as interfaces + complete dim=2

- `WARNING: [HLS 200-960] Cannot flatten loop 'KV_V' (linear_attention.cpp:37:5) in function 'linear_attention' the outer loop is not a perfect loop because there is nontrivial logic before entering the inner loop.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v10** — C1  DATAFLOW, Kp and Qp shared  <-- expect 200-779

- `ERROR: [HLS 200-779] Non-shared array 'Kp_l' (linear_attention.cpp:328) failed dataflow checking: it can only have a single reader and a single writer.`
- `ERROR: [HLS 200-779] Non-shared array 'Qp_l' (linear_attention.cpp:330) failed dataflow checking: it can only have a single reader and a single writer.`
- `ERROR: [HLS 200-70] Pre-synthesis failed.`

**v11** — C2  DATAFLOW, Kp and Qp duplicated by hand

- `INFO: [XFORM 203-712] Applying dataflow to function 'linear_attention' (linear_attention.cpp:360:1), detected/extracted 9 process function(s):`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'op_out'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:107:5) in function 'op_num'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'op_num'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_V' (linear_attention.cpp:37:5) in function 'op_kv'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'op_kv'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'op_ksum'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'op_den'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LDD_N' (linear_attention.cpp:191:3) in function 'load2d_df_dup.1'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LDD_N' (linear_attention.cpp:191:3) in function 'load2d_df_dup'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'load2d_df'.`

**v12** — D1  flat pool layout, pipeline

- `INFO: [XFORM 203-541] Flattening a loop nest 'LDF_N' (linear_attention.cpp:427:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_V' (linear_attention.cpp:440:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:438:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:452:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_V' (linear_attention.cpp:465:5) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:463:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:477:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:495:3) in function 'linear_attention'.`

**v13** — A7  16 LANES: tailored cyclic-16 + unroll 16

- `INFO: [XFORM 203-11] Balancing expressions in function 'op_num' (linear_attention.cpp:105:7)...63 expression(s) balanced.`
- `INFO: [XFORM 203-11] Balancing expressions in function 'op_kv' (linear_attention.cpp:35:5)...253 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'op_num'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'op_kv'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'linear_attention'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'linear_attention'.`

**v14** — C3  16 LANES + dataflow + duplication  <-- head-to-head

- `INFO: [XFORM 203-712] Applying dataflow to function 'linear_attention' (linear_attention.cpp:360:1), detected/extracted 9 process function(s):`
- `INFO: [XFORM 203-11] Balancing expressions in function 'op_num' (linear_attention.cpp:105:7)...63 expression(s) balanced.`
- `INFO: [XFORM 203-11] Balancing expressions in function 'op_kv' (linear_attention.cpp:35:5)...253 expression(s) balanced.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'OT_N' (linear_attention.cpp:163:3) in function 'op_out'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'NM_N' (linear_attention.cpp:105:3) in function 'op_num'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KV_D' (linear_attention.cpp:35:3) in function 'op_kv'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'KS_D' (linear_attention.cpp:61:3) in function 'op_ksum'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'DN_N' (linear_attention.cpp:133:3) in function 'op_den'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LDD_N' (linear_attention.cpp:191:3) in function 'load2d_df_dup.1'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LDD_N' (linear_attention.cpp:191:3) in function 'load2d_df_dup'.`
- `INFO: [XFORM 203-541] Flattening a loop nest 'LD_N' (linear_attention.cpp:178:3) in function 'load2d_df'.`
- `WARNING: [HLS 200-885] The II Violation in module 'op_kv' (loop 'KV_D_KV_V'): Unable to schedule 'load' operation 32 bit ('V_11_load', linear_attention.cpp:51) on array 'V_11' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'V_11'.`
- `WARNING: [HLS 200-885] The II Violation in module 'op_kv' (loop 'KV_D_KV_V'): Unable to schedule 'load' operation 32 bit ('Kp_11_load_2', linear_attention.cpp:35) on array 'Kp_11' due to limited memory ports (II = 2). Please consider using a memory core with more ports or partitioning the array 'Kp_11'.`
- `WARNING: [HLS 200-885] The II Violation in module 'op_kv' (loop 'KV_D_KV_V'): Unable to schedule 'load' operation 32 bit ('V_11_load_5', linear_attention.cpp:51) on array 'V_11' due to limited memory ports (II = 3). Please consider using a memory core with more ports or partitioning the array 'V_11'.`
- `WARNING: [HLS 200-885] The II Violation in module 'op_num' (loop 'NM_N_NM_V'): Unable to schedule 'load' operation 32 bit ('SV_12_load', linear_attention.cpp:121) on array 'SV_12' due to limited memory ports (II = 1). Please consider using a memory core with more ports or partitioning the array 'SV_12'.`

