# BarrierFlow — A Ground-Up Explanation

This explains what the project is and what we found, starting from nothing.
Every term is defined the first time it is used, and the story is told in the
order it happened, including the parts we got wrong.

For the complete technical record and all numbers, see
[`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## 1. The setting

### What we are building for

An **FPGA** (Field-Programmable Gate Array) is a chip full of blank logic you
wire up yourself. Instead of writing software that runs on a fixed processor,
you describe a circuit and the chip becomes that circuit.

Our target is a **Xilinx XC7A100T**, the chip on a Nexys A7 board. It gives you:

| Resource | How many | What it is |
|---|---:|---|
| **LUT** (look-up table) | 63,400 | the basic unit of logic — a tiny truth table |
| **Flip-flop** | 126,800 | one bit of memory that updates on a clock edge |
| **BRAM36** (block RAM) | 135 | a dedicated memory block, 36 kilobits each |
| **DSP48** | 240 | a hardware multiplier-accumulator |

We want the circuit to run at **100 MHz** — one hundred million clock ticks per
second. That is the target the board's oscillator provides.

### The thing that matters most

A block RAM has exactly **two ports**. A port is a doorway: per clock tick, one
port can do one read *or* one write. Two ports, two accesses per tick. That is a
hard physical fact about the silicon, not a configuration choice.

Hold onto that number. Almost everything in this project follows from it.

### What we are building

**Attention** is the core operation of a transformer neural network. You do not
need to know what it computes — what matters is its *shape*. It is a handful of
large matrix multiplications and reductions, with data flowing between them:

```
     K ──┐
         ├──► kv ──┐
     V ──┘         ├──► num ──► out
     Q ────────────┘
     K ──► ksum ──► den ──► inv ──┘
```

Each box is an **operation**. Each arrow is a **tensor** — an array of numbers
one operation writes and another reads. This picture is a **dataflow graph**, or
**DAG** (directed acyclic graph: arrows have direction, and there are no loops).

---

## 2. The problem

### Where the trouble starts

Look at the graph. `kv` and `ksum` both read `K`, and neither depends on the
other. So they can run **at the same time** — that is what the DAG says.

But suppose `kv` reads 8 numbers from `K` per tick and `ksum` reads 8 more. That
is 16 reads per tick from one array. The array lives in block RAM. Block RAM has
**two ports**.

You asked for 16 accesses per tick from hardware that can do 2.

### Why this is not obvious

The DAG is perfectly happy. Every textbook scheduling analysis says these
operations are independent and may overlap. The dependence analysis is *correct*
— and it answers the wrong question.

- **The question everyone asks:** may these operations run at the same time?
- **The question that decides whether the chip works:** can the memory *feed*
  them at the same time?

We call the second property **port realizability**. A schedule is
port-realizable if, in every clock tick, every memory it uses receives no more
requests than it has ports.

### What goes wrong if you ignore it

Nothing announces itself. The synthesis tool silently duplicates the array —
spending memory blocks nobody budgeted for — or the control logic stalls, or the
design is simply wrong. You find out late.

---

## 3. The vocabulary

Terms as they will be used from here.

| Term | Meaning |
|---|---|
| **Tensor** | an array of numbers flowing between operations |
| **Operation** | one computation node; can be configured with more or fewer **lanes** |
| **Lanes** | how many elements an operation processes per tick. More lanes = faster = more memory traffic |
| **Schedule** | which tick each operation starts on |
| **Makespan** | total ticks from start to finish. Lower is better |
| **Pool** | one physical memory built out of block RAMs, possibly holding several tensors |
| **Bank** | a pool split into pieces so different pieces can be accessed at once |
| **Replica** (mirror) | a whole copy of a pool, so two readers can read at once |
| **Port pressure** | how many accesses per tick a pool is being asked for |
| **Lifetime** | the span of ticks during which a tensor's contents must survive |

### Banking, in one picture

If one array is one memory, it has 2 ports. If you split it into 4 **banks** by
address — bank = address mod 4 — you have 4 memories with 2 ports each, so 8
accesses per tick, *provided the addresses being read fall in different banks*.

That proviso is the whole game. Banking only helps if the access pattern
cooperates.

### Replication, in one picture

If four readers all want the *same* address, banking cannot help — same address,
same bank. Instead you keep **replicas**: complete copies. Four copies, four
readers, everyone reads their own copy. Costs four times the memory.

---

## 4. The two graphs

The insight the project is built on is that two different constraints get
conflated, and separating them is what makes the problem tractable.

**Graph 1 — lifetime interference (G_L).** Two tensors are connected if their
lifetimes overlap. If they *don't* overlap, they can share the same addresses —
one is finished with the memory before the other needs it. This is about
**capacity**: how much memory you need.

**Graph 2 — port pressure (G_P).** Two tensors are connected if putting them in
the same pool would demand more accesses per tick than the pool has ports. This
is about **bandwidth**: how fast you can get at the memory.

They pull in opposite directions. Packing tensors together saves capacity and
costs bandwidth. Separating them saves bandwidth and costs capacity.

| | G_L (lifetime) | G_P (port pressure) |
|---|---|---|
| Asks | may these share an **address**? | may these share a **port set**? |
| Resource | capacity | bandwidth |
| Fix by | packing elsewhere | splitting, banking, replicating, serializing |

A compiler that reasons about only one of them will always be wrong about the
other.

---

## 5. What the compiler does

BarrierFlow takes an attention graph and a chip, and chooses — **together**, not
in sequence:

1. how many lanes each operation uses,
2. what tick each operation starts on,
3. which tensors share which pools,
4. which tensors share addresses (only if lifetimes allow),
5. how each pool is banked,
6. how many replicas each pool has,
7. what kind of routing network connects requests to banks,
8. which operations to deliberately slow down so others can proceed.

The output is a complete physical description: a schedule plus a memory plan,
where **every tick is provably feasible on the real ports**.

"Together" matters. Section 4.6 of `EXPERIMENTS.md` shows the ablation: freeze
the memory and let the scheduler do everything, and the design is **8x slower**,
because the only way to fix a port conflict without touching memory is to stop
running things in parallel.

---

## 6. What we found, in the order we found it

This is the part worth reading, because several answers were wrong first.

### 6.1 The premise holds

On real attention graphs, **9–14% of the ticks** in a normally-scheduled
parallel design are not port-realizable. Not a rounding error, not a pathological
construction — ordinary attention on an ordinary chip.

On deliberately adversarial graphs (independent branches all hammering one
array), it is 99.9%.

### 6.2 Reaching the ceiling is not the same as being fast

Here is a result that looks bad until you understand it.

On linear attention, BarrierFlow is **1.02x** faster than running everything
sequentially. That sounds like failure.

But the workload has a chain — `kv -> num -> out` — that is 97.8% of the total
time. Everything else is 2%. **No scheduler on earth can beat 1.023x here**,
because there is nothing to overlap. BarrierFlow gets 1.023x. It reaches the
theoretical ceiling exactly.

On workloads that *do* have balanced parallel work — Nyström's three landmark
products, multi-query's per-head matrix multiplies — the ceilings are 1.58x to
2.18x, and BarrierFlow reaches those too.

**The lesson: measure a compiler against what is achievable, not against a round
number.** Which is also why this is not a speed paper — see §7.

### 6.3 The interesting failure

Multi-query attention with 3 heads has a ceiling of 2.18x. BarrierFlow returns
1.48x.

Why? The fully parallel design needs **146 memory blocks** and the chip has
**135**. BarrierFlow correctly refuses to emit a design that does not fit, and
returns the best legal one instead.

Give it a bigger chip and it reaches 2.10x exactly. **The device ran out of
memory before it ran out of parallelism** — which is the whole thesis, stated in
resource terms.

### 6.4 Obvious approaches are strictly worse

We implemented two heuristics a competent engineer would write:

- bank each array to cover its own peak demand;
- mirror each read-only array to cover its own peak reads.

On every attention workload, both spend **1.3x–3.0x the memory and are still
illegal**. Not "slightly worse" — dominated on both axes at once.

The reason is structural: per-tensor reasoning cannot see that the conflict is
*between* tensors sharing a port set. So it over-provisions each array
individually and still leaves the pool over-subscribed.

### 6.5 Then we built the hardware, and found the model was lying

Everything above is analytical — a model of a chip, not a chip. So we generated
real Verilog and ran it through Vivado, Xilinx's synthesis tool.

**The memory model was exact.** Every pool, every design, predicted tile count
equal to measured. It has stayed exact through ten rounds.

**The routing model was 89x under.**

Here is what we had missed. Block RAMs use no LUTs — they are dedicated silicon.
So *all* of a memory pool's logic cost is the network that routes requests to
the right bank. We had costed that as roughly `banks x 32`. Reality was
89 times more.

Designs that looked comfortable were unbuildable. The 16-lane linear attention
design needed **116,661 LUTs on a 63,400-LUT chip**.

### 6.6 Most of that cost was avoidable

This is the project's central technical idea, and it is worth explaining
properly.

A **crossbar** is the general routing network: any request can reach any bank.
It costs roughly (banks x requests) worth of multiplexing, and it is expensive.

But look at how attention actually reads memory. An operation with 16 lanes
reads 16 *consecutive* addresses — or addresses at a constant stride. That is
not an arbitrary pattern. If lane *k* reads address `base + k*d`, then in bank
space it lands in bank `(S + k*d) mod B` where `S` depends on the base.

Every lane's bank is a *fixed offset* from every other lane's. Only the starting
point moves at runtime.

A network that shifts everything by a runtime amount is a **barrel rotation**,
and it is far cheaper than a crossbar — logarithmic instead of quadratic. And
the fixed offsets in front of it are a **permutation**, which in hardware is
just wires crossing over. Free.

So: **reason about the pattern in bank space, and the expensive network becomes
a cheap one plus wiring.**

Measured, on 66 geometries built both ways: the rotation is **0.17x** the
crossbar's LUTs at the sizes that matter, and runs faster. At the largest point
we tested, the crossbar needs 146,586 LUTs — more than twice the chip — and the
rotation needs 18,394.

### 6.7 A one-word fix

One tensor resisted. `Kp` is read *transposed*, so consecutive lanes are one
row-pitch apart. The pitch was 64, the bank count 16, and 64 mod 16 = 0 — every
single lane lands in the **same bank**. Worst possible case, and no permutation
network can help, because the lanes genuinely collide.

The fix is not a better network. It is to **pad the array's row pitch by one
word**. Now the stride is 65, and 65 mod 16 = 1 — every lane lands in a
different bank, and the routing is the plain rotation with no permutation at all.

One wasted word per row turned the hardest case into the easiest.

*(We got this wrong first. An earlier write-up claimed the fancy stride router
would fix `Kp`. It cannot — when `gcd(stride, banks) > 1` no permutation helps.
The router is insurance; the padding did the work.)*

Together these transformations cut linear attention from **116,661 modelled LUTs
to about 12,000, with no change to the schedule at all.** The design became
buildable.

### 6.8 Then we measured *time*, and it was eight times too slow

Area is not the only thing that has to work. A circuit also has to **close
timing**: every signal must settle within one clock tick.

Round 4 measured that for the first time. The design ran at **12.3 MHz** against
the 100 MHz it needed.

The cause was not the routers. It was a piece of bookkeeping.

Inside each memory pool there was a **rank** computation: for each incoming
request, count how many earlier requests want the same bank. It was written as a
loop that walks every earlier slot in turn — 32 slots, 32 steps, each depending
on the last. In hardware that is a chain of 95 logic levels, and a signal cannot
cross 95 levels in one tick at 100 MHz.

Rewriting it so each slot counts *independently* — mark which earlier slots
collide, then count the marks in one balanced tree — took it from 95 levels to
**10**, and from 12.3 MHz to **75.9 MHz**.

### 6.9 The same lesson, twice

75.9 MHz was still not 100. The remaining path was 86.6% wire delay, which read
as "the logic is done, the rest is physical". So we built a **pipeline
register** — an extra stage that gives the long wires their own tick, at the
cost of one tick of latency.

It got us to 88.9 MHz. Still short. **And the logic depth did not change — still
10 levels.**

That was the clue. A register that splits a path in half should halve its depth.
One that does not is sitting at the *end* of the path, not the middle.

Reading the timing report line by line showed that **7 of those 10 levels were
the same rank computation** — the one we had already made fast. And the pool it
was in had exactly **one replica**. The rank exists to deal reads out across
multiple copies. With one copy, there is nothing to deal.

It was computing an answer nobody needed, and sitting in the middle of the
critical path to do it.

Making it conditional:

| | before | after |
|---|---:|---:|
| F_max | 75.9 MHz | **114.1 MHz** |
| LUT | 9,107 | **3,636** |

**The design closed, and got 60% smaller.** And the pipeline register — the
thing we built to fix this — turned out to *hurt* once the real problem was
gone, so it was switched off. No extra latency, no schedule change.

Twice in a row, the slowest thing in the chip was **diagnostic logic that did
nothing**. First its shape, then its existence. Both invisible to four rounds of
area reports, because both were small — just badly placed.

### 6.10 An honest model beats a clever transformation

One memory in the Nyström design still missed timing: 85.7 MHz. It held one
tensor read sixteen different ways at once, and the planner had given it a
crossbar.

We were about to write a new hardware transformation for it. Instead, we had
just refitted the cost model against fresh measurements — and the refit made
replicated crossbars *more expensive*, which is what they had always been.

With honest prices, the planner stopped choosing a crossbar. It bought 8 more
memory blocks and used a rotation instead.

| Nyström's problem pool | before | after |
|---|---:|---:|
| LUT | 4,736 | **1,752** |
| F_max | 85.7 MHz | **116.0 MHz** |

**No hardware change at all.** The compiler made a better decision because it
finally knew what things cost.

### 6.11 The model was wrong in an instructive way

Comparing the calibration sweep against the real designs, they disagreed by 40%
— and in *opposite directions* depending on size. That is not noise; noise does
not have a sign that flips.

First hypothesis: a missing term for the number of "runs". **Wrong**, and the
data said so in one query — configurations differing only in that came back
within 6 LUTs.

The real answer came from reading the Verilog. The hardware builds two rotation
networks, but ties the second one's inputs to zero when there are few enough
requests — so the synthesis tool **deletes it entirely**. The cost does not grow
smoothly with the request count; it *steps* when the second network switches on.

```
requests    2     4     8    16    32
LUTs      971  1294  1717  1770  3450
                          ^     ^
                    flat, then doubles
```

Modelling "how many rotation networks are live" instead of "how many requests"
took the prediction error from **9.3% to 1.6%**, with the same number of
parameters. The formula did not get more complicated — it got more *correct*.

### 6.12 The last stubborn case

One memory was read by four different operations in the same tick. Each one's
access pattern was a perfectly good progression on its own — but the hardware
dealt requests to replicas by *which bank they hit*, which shuffled the four
operations together. After shuffling, no copy saw a clean pattern, so it needed
a crossbar no matter how many copies it had.

The fix was to deal by **source** instead: copy 0 serves these two operations,
copy 1 serves those two. Now each copy sees whole, clean access patterns and can
use the cheap rotation.

| That pool | as a crossbar | dealt by source |
|---|---:|---:|
| LUT | 4,736 | **1,098** |
| F_max | 86.9 MHz | **130.6 MHz** |

Both numbers are measured, not modelled — we happened to have built that exact
configuration both ways. **4.3x less logic and 44 MHz faster.** The project's
last crossbar became its fastest memory.

---

### 6.13 We tested our own claim against the real tool, and it was wrong

There is an obvious objection to all of this:

> *"Vitis HLS — the industry-standard tool for turning C++ into FPGA circuits —
> already lets you write `#pragma array_partition` to split an array into banks.
> What does this project add?"*

Our answer had been: HLS has no notion of two independent operations contending
for one array's ports in the same cycle. So we built the smallest experiment
that could settle it — one array, three concurrent readers, more accesses per
tick than the two ports allow — and ran it.

**We were wrong.** With no pragma at all, HLS split the array into three banks
nobody asked for, kept full throughput, and used *fewer* memory blocks than the
single-reader control. It then did the same on a case built specifically to
defeat it. It also beat the pragma an experienced engineer writes by reflex:
`cyclic factor=4` is the natural choice for three accesses, and it is wrong
here, because the three addresses are 1024 apart and 1024 is divisible by 4 —
all three land in the same bank anyway.

That sentence had to come out of the paper. A reviewer with a terminal would
have disproved it in ten minutes.

### 6.14 What survived, and why it is a better claim

The narrower version is harder to argue with because every clause was measured:

> HLS fixes port contention **locally** — it re-banks an array it owns, pays for
> the fix in memory without checking what it pays, and where it stops is not
> analysis but **concurrency**.

Three things hold that up.

**It overpays.** On the hard case it chose three banks of 1,366 words to hold
4,096 words of data. No duplication — just an awkward division — and 1,366-word
banks waste half a block each. It spent 12 memory blocks where 8 holds the data,
picked the split that fixed the timing, and never asked what the memory cost.

**It cannot touch a memory it does not own.** If the array is an input to the
function rather than internal, HLS has nothing to rewrite, and simply runs at
half speed.

**It refuses the case we care about outright.** Ask for two concurrent processes
reading one array and HLS does not analyse the ports — it declines to build the
program:

```
[HLS 200-779] Non-shared array 'Kp_l' failed dataflow checking:
              it can only have a single reader and a single writer.
```

Both shared arrays in the real workload, at once. The documented workaround
pragma gives the identical error. **HLS's answer to "two operations share one
memory" is that you may not write that program** — duplicate the array by hand
and pay for it, or run them one after the other.

That is exactly what a BarrierFlow pool is.

### 6.15 The comparison on the real workload

Same operator, same chip, same clock, fourteen configurations with identical
arithmetic — only the pragmas differ, and the sweep includes using no pragmas at
all:

| | memory blocks | ticks | fits the chip? |
|---|---:|---:|---|
| HLS, best that fits | 38 | 1,073,364 | yes |
| HLS, fastest of any kind | 330 | 37,085 | **no — 2.4x the memory** |
| HLS, fastest that is legal *and* concurrent | 178 | 49,185 | **no — 1.3x** |
| **BarrierFlow** | **33** | 70,941 | **yes** |

**Every HLS configuration that reaches our speed does not fit the chip. Every
one that fits is fourteen times slower.**

One honesty note that belongs here rather than in a footnote: HLS also allocates
1.57x the raw storage we do, because it never overlays two tensors in one
memory. That is real, but it is the *lifetime aliasing* result from §4 — a
different contribution — and folding it into the port argument would be counting
the same win twice.

## 7. Where it ended up

All six designs now build, fit, and run above 100 MHz:

| design | memory blocks | LUTs | speed |
|---|---:|---:|---:|
| synth4br | 10 | 1,493 | **130.6 MHz** |
| dense attention | 16 | 3,572 | 113.5 MHz |
| linear (8 lanes) | 40 | 2,389 | 120.8 MHz |
| linear (16 lanes) | 33 | 3,677 | 114.1 MHz |
| multi-query | 32 | 5,363 | 113.5 MHz |
| Nyström | 32 | 5,260 | 113.9 MHz |

The memory-size prediction was **exactly right on every one**, for the tenth
round running. The logic-size prediction is within **2.9%** on average.

The 16-lane linear attention design — reported unbuildable for three rounds —
uses **5.8% of the chip's logic** and runs at 114 MHz.

### What this is, and is not, evidence for

**It is** evidence that memory synthesis, not scheduling, decides whether an
attention accelerator fits; that reasoning about access patterns in bank space
collapses the cost of the interconnect; and that a cost model can be accurate
enough to make design decisions with.

**It is not** a full accelerator. Only the memory system is built and measured —
the arithmetic units are modelled, not synthesized. Nothing has run on a real
board. And the speedups are small on two of the workloads, because those
workloads have no parallelism to give.

The HLS comparison is **one tool, one workload, one size**. It does not show
the ratios hold elsewhere, and the fastest HLS points were never placed and
routed — they are estimates for designs that exceed the chip, which is enough
to say they do not fit and nothing more.

That last point is why this should be read as a result about **feasibility and
area**, not about speed. The interesting claim is not "1.02x faster". It is
"the design that three rounds of analysis called impossible fits in 5.8% of the
chip and runs 14% above target, and here is exactly why."

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **BRAM36** | one block RAM, 36 kilobits, **two ports** |
| **Bank** | a slice of a pool by address, so slices can be accessed simultaneously |
| **Barrel rotation** | a network that shifts a whole vector by a runtime amount; cheap |
| **Crossbar** | a network where anything can reach anything; general and expensive |
| **DAG** | directed acyclic graph — the dataflow picture |
| **F_max** | the fastest clock a circuit can run at |
| **Fixed permutation** | a rearrangement known at build time; in hardware it is just wires |
| **G_L / G_P** | the lifetime-interference and port-pressure graphs |
| **Lane** | one parallel element of an operation; more lanes, more memory traffic |
| **Logic levels** | how many LUTs a signal passes through in one tick; more = slower |
| **LUT** | look-up table, the FPGA's unit of logic |
| **Makespan** | total execution time in clock ticks |
| **Out-of-context synthesis** | building one module alone, to measure just it |
| **Place and route** | deciding where logic physically sits and how wires connect it |
| **Pool** | one physical memory the compiler builds, holding one or more tensors |
| **Port** | a doorway into a memory: one access per tick |
| **Port realizability** | every tick's memory demand fits the ports available |
| **Rank** | how many earlier requests want the same bank as this one |
| **Replica / mirror** | a whole copy of a pool, so more readers can be served |
| **Row pitch** | the address distance between consecutive rows of a 2-D array |
| **Slack / WNS** | time to spare on the slowest path; negative means too slow |
| **Stride** | the address distance between consecutive lanes of one access |
| **Synthesis** | turning a hardware description into a netlist of real chip resources |
