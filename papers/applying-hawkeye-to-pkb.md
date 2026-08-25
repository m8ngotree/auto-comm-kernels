# Applying Hawkeye to hillclimb ParallelKernelBench

Notes from reading [`hawkeye.pdf`](hawkeye.pdf) (Tschand, Ramakrishnan, Ingare, Guo, Ma, Wan, Arora, Mirhoseini, Reddi — Harvard/Stanford/Together AI/Caltech) and [`parallelkernelbench.pdf`](parallelkernelbench.pdf) (Chan, Paek, Guo, Arora, Fu — Stanford/Together AI/UCSD/Caltech), against the actual [`ParallelKernelBench/`](../ParallelKernelBench) codebase.

## What Hawkeye actually does

Hawkeye's core object is a **taxonomy**: rows are recurring optimization strategies (MMA/tensor-core issue, async data-movement pipeline, shared-memory layout/swizzle, vectorized load, quantized-MMA cascade — 10 rows total), columns are target GPU architectures (Ampere, Hopper, Blackwell, MI350). Each **cell** is one expert-authored unit test — a minimal, correct, *profiled* kernel fragment demonstrating that one optimization on that one architecture, exposed as a callable with a short usage note. That's it: 10 unit tests per architecture, full stop, regardless of how many downstream workloads exist.

The agent loop (their Figure 3): given a PyTorch reference workload and the unit-test column for the target architecture, the agent edits, compiles, executes in a sandboxed GPU, and profiles. A per-row profiling counter tells it whether a targeted optimization actually fired (not just "did it compile"). It composes unit tests into the kernel one bottleneck at a time, and correct kernels that beat the prior best get added to a **workspace** the agent can condition on for the *next* workload on the same architecture — so optimizations discovered for workload A become available in-context when the agent tackles workload B.

The paper's ablations (Section 4.4, Figure 6) are the load-bearing result: they tried five alternative context structures — bare DSL kernels (algorithm w/o hardware syntax), raw architecture docs, curated doc excerpts, few-shot production kernels (CUTLASS/Composed Kernel), and isolated PTX-abstraction wrappers — and every one plateaus well below Hawkeye, each for a *different, diagnosable* reason:

| Baseline | Failure mode |
|---|---|
| DSL kernels (e.g. Triton FLA) | has the algorithm, no path to architecture-native primitives — falls back to older-generation syntax |
| Raw/augmented docs | primitives are present in the corpus but split across chapters — agent can't compose them |
| Few-shot production kernels | compositions are finished and can't be decomposed back into reusable primitives |
| PTX-abstraction wrappers | correct syntax for each primitive in isolation, but no signal about how to *stack* them |

Hawkeye wins specifically because each cell is **minimal + complete + paired with a firing signal**, so the agent never has to reassemble an optimization from scattered context or infer it from a monolithic reference kernel.

## Where this maps onto PKB, concretely

The repo already has the *harness* half of Hawkeye's loop built: [`kernelgen/generate_kernel_agent.py`](../ParallelKernelBench/kernelgen/generate_kernel_agent.py) runs `mini-swe-agent` in exactly Hawkeye's Figure 3 pattern — edit, then a `--remote-dryrun-command` / `--remote-eval-command` against [`run_local.py`](../ParallelKernelBench/run_local.py) for compile/correctness/perf feedback. The PKB paper's own Appendix E agentic harness (same `mini-swe-agent`, 20-turn budget) is the evaluation this script implements. **You don't need to build the loop — it exists.** What's missing is the *context structure* Hawkeye shows actually matters.

PKB's current single-shot prompt ([`kernelgen/prompts.toml`](../ParallelKernelBench/kernelgen/prompts.toml), reproduced as Listing 2 in the PKB paper's Appendix A) is closest to Hawkeye's **curated-abstractions baseline**: one generic in-context example (`symmetric_add` — just the symmetric-heap allocation + P2P pointer-dereference boilerplate) plus prose instructions ("prioritize device-side communication," "maximize compute-communication overlap"). It gives syntax for the primitives but, per Hawkeye's own ablation, exactly this structure is what plateaus 2–4x below a taxonomy — because composing multiple primitives into one coherent kernel requires reasoning the wrappers alone don't encode.

This is *empirically visible* in PKB's own results, not just theoretically likely. PKB Figure 5's communication-mechanism table is the smoking gun:

| Model | Copy Engine | SM load/store | NVLS `multimem` | TMA |
|---|---|---|---|---|
| GPT-5.5 | 46.4% | 100% | 7.1% | 0% |
| Gemini 3 Pro | 70.8% | 100% | 12.5% | 0% |
| GLM-5.2 | 100% | 100% | 0% | 0% |

Every generated kernel across every model uses the two *simplest* transfer mechanisms almost exclusively and essentially never reaches NVSwitch in-network reduction (`multimem`) or TMA bulk-async transfer — this is precisely the "agent falls back to older-generation primitives it has stronger priors for" failure mode Hawkeye's Figure 2a documents for GPU architectures. Same shape of gap, different axis (communication mechanism instead of tensor-core generation).

## Proposed taxonomy shape for PKB: rows only, no columns

Hawkeye's grid is optimization-strategy × architecture *specifically because*, in their setting, the same optimization concept requires genuinely incompatible instructions on different chips (Hopper `wgmma` will not run on Ampere; Blackwell's `tcgen05` targets a different accumulator memory, TMEM, entirely). Their own results (Figure 2a) show pass@1 on the taxonomy's unit tests *dropping* as GPU generation increases — direct evidence that architecture is the thing driving difficulty in their setting, which is what justifies spending a column axis on it.

We checked whether the same is true for PKB before assuming a column axis was warranted at all — first by considering "transfer mechanism" (copy engine / SM load-store / TMA / NVLS `multimem`) as a candidate axis, then by checking what PKB's own paper says about architecture directly.

**Transfer mechanism doesn't work as a column axis.** It fails the test a real column axis has to pass: every row needs a distinct, meaningful cell for every column. "Vectorized width selection" (row 3 below) doesn't apply to the Copy Engine (a host-issued bulk `memcpy` has no per-thread load width to choose) or to `multimem` (fixed-width instructions). Worse, two of the rows we identified — NVLS in-switch reduction and TMA orchestration — *are themselves* particular mechanisms, so a "mechanism" column crossed against "mechanism" rows is circular. Mechanism choice is a row-level decision, not an orthogonal axis.

**Architecture doesn't work either, and PKB's own data says so directly.** PKB's Appendix G reruns their full evaluation on 4×B200 (Blackwell) instead of 4×H100 (Hopper) — identical models, identical 87 problems, only the chip changed. Result: correctness stays below 30% and speedup-rate stays below 20%, both essentially unchanged from Hopper. Their own conclusion: *"switching to Blackwell does not resolve the kernel slowness observed on Hopper, suggesting that the bottleneck lies not in hardware generation but in the fundamental difficulty LLMs face in reasoning about multi-GPU parallelism."* That's the opposite of Hawkeye's finding for single-GPU kernels. So an architecture column, however faithful it'd be to Hawkeye's literal structure, wouldn't be tracking the thing that's actually causing PKB's difficulty. (PKB is also, per Appendix H, deliberately scoped to one topology — intra-node H100/B200 + NVSwitch — for now; multi-topology support is explicitly future work, not something today's benchmark needs a taxonomy to span.)

**Conclusion: the PKB taxonomy is a flat list of rows, not a 2-D grid.** Each row gets exactly one worked kernel + one firing check, targeting H100 (PKB's primary evaluated hardware). If a future architecture genuinely turns out to need different code for a given row — worth checking empirically rather than assuming — that row can grow a column later. Nothing else needs to.

### Grounding the rows against all 87 problems, not just the paper's examples

Counted which NCCL collective each of the 87 `reference/*.py` files actually calls, and which problems pair communication with real compute (matmul/softmax) in the same reference kernel — a fusion signal:

| Collective family | # of 87 problems | % |
|---|---|---|
| `all_to_all` (incl. `_single`) | 35 | 40% |
| `all_gather` (incl. `_into_tensor`) | 32 | 37% |
| `all_reduce` | 24 | 28% |
| `reduce_scatter` | 7 | 8% |
| `broadcast` | 5 | 6% |
| point-to-point ring (`isend`/`irecv`/`P2POp`) | 6 | 7% |
| bare `scatter`/`gather`/`reduce` | ≤3 each | teaching-only (problems 4–6) |
| **communication paired with real compute** | **36** | **41%** |

Two things this changed versus going off the paper alone:

- **`all_gather` is the largest single bucket (32), bigger than `all_reduce` (24).** The paper's prose examples lean on all-reduce-flavored intuition (it's problem 1, the running example throughout); a taxonomy built from that alone would under-weight the actual largest pattern.
- **The ring/point-to-point pattern (6 problems: ring attention 54–58, boundary exchange 71) is architecturally distinct and has zero worked examples anywhere in the repo.** It's a loop of paired sends/receives with double-buffering, not one collective call. The repo's own [`kernelgen/`](../ParallelKernelBench/kernelgen) directory already ships example kernels for all-reduce and all-to-all (`solutions_ex_allreduce.py`, `solutions_ex_alltoall.py`, plus ParallelKittens variants of each) but nothing for all-gather (despite being the biggest bucket) or for the ring pattern — a gap invisible from the paper's text alone.

### The rows: recurring optimization strategies

Each row still targets one of PKB's underlying hardware paths for moving bytes between GPUs — copy engine (CE, host-launched bulk DMA), SM load/store (LSA, threads reading/writing peer memory directly via UVA), TMA (Hopper/Blackwell's dedicated async bulk-tile engine, tracked via an `mbarrier`), and NVLS `multimem` (an LSA-issued instruction that routes through the NVSwitch chip for in-network reduction, PKB's own background section §2.1 treats it as a special mode of LSA rather than a fully separate mechanism, though Figure 5 measures it as its own category since only it gets switch-side compute). These four mechanisms just aren't a second axis crossed against every row — they're baked into which row applies where, per the note above.

1. **Symmetric-buffer P2P setup & lifecycle** — allocate/rendezvous/cache the peer-addressable buffer handle. Foundational; every non-CE-only kernel needs it. Already demoed once, minimally, in [`kernelgen/prompts.toml`](../ParallelKernelBench/kernelgen/prompts.toml)'s in-context example.
2. **Gather/scatter pull-pattern via SM load/store** — each thread computes its own source peer + index and pulls directly, replacing the reference's stage-then-copy `all_gather`/`reduce_scatter` shape. Targets the *largest* bucket (all-gather family, 32/87). PKB's own Figure 13 (Ulysses kernel) is a worked example of exactly this.
3. **Vectorized width selection** — pick 128-bit/`uint4` vs. narrower loads based on runtime buffer alignment. PKB's Figure 11 shows a model discovering this unprompted — evidence it's learnable, just not reliably composed with the rest of the stack.
4. **Ring/neighbor P2P exchange with double buffering** — the pattern with zero existing worked examples (§ above). Targets ring-attention + boundary-exchange (6/87), and is the single highest-value gap to fill first since it's both a real chunk of the benchmark and completely unrepresented in current context.
5. **NVLS `multimem` in-switch reduction** — targets the all-reduce/broadcast-shaped bucket (24 + 5 = 29/87, ~33%). Near-absent in generated kernels per Figure 5's table (0–12.5% usage across models).
6. **TMA bulk-async orchestration with mbarrier** — cross-cutting; applies once you want movement to overlap with compute via the dedicated async engine instead of burning SM cycles on LSA loads. The other near-absent mechanism in Figure 5 (0% usage, every model).
7. **Collective+compute fusion / stream overlap** — the "final boss" row: combine any of rows 2–6 with the surrounding matmul/softmax/reduction so communication hides behind independent compute. Empirically grounded — 36/87 (41%) of problems pair communication with real compute in the reference kernel, not a one-off (PKB Figure 4's GEMM+AllGather fusion is the worked example of the payoff).

Each cell would be a small standalone kernel + a firing check — and PKB already has the substrate for the firing check built: its **communication-aware roofline** (`T_roof = max(FLOPs/P_peak, Bytes_mem/B_mem, Bytes_comm/B_comm)`, phase-aware, Appendix D) gives a per-phase utilization `U_i` that plays the exact role of Hawkeye's "per-row profiling counter." A cheap SASS/PTX grep (`cuobjdump | grep multimem` / `grep cp.async.bulk`) as a secondary check would confirm the *mechanism* fired, not just that utilization rose for some other reason.

Cross-workload reuse (Hawkeye's workspace) maps onto grouping PKB's 87 problems by **binding resource** — PKB's own Table 6 already stratifies all 87 problems into NVLink-bound (65), HBM-bound (16), and compute-bound (6). Accumulating solved kernels within each bucket and conditioning later same-bucket problems on them is a direct port of Hawkeye's workspace mechanism, just keyed on binding-resource bucket instead of architecture column since there's only one row axis here.

## What this would take to actually build

- **Author ~7 minimal unit-test kernels**, one per row above. [`kernelgen/solutions_ex_allreduce.py`](../ParallelKernelBench/kernelgen/solutions_ex_allreduce.py), [`solutions_new_allreduce_parallelkittens.py`](../ParallelKernelBench/kernelgen/solutions_new_allreduce_parallelkittens.py), and the sibling `alltoall` files are embryonic versions of exactly this pattern already living in the repo — Hawkeye's contribution would be formalizing them into a taxonomy with paired firing checks rather than one-off examples. Given the gap analysis above, **rows 2 (all-gather pull-pattern) and 4 (ring P2P exchange) are the highest-value to write first** — they cover the two largest/least-represented problem buckets and have no existing example to build from, unlike all-reduce/all-to-all.
- **Replace the static `prompts.toml` system prompt** with a retrieval step keyed on the problem's category (`utils/problem_id.py` already classifies problems) that injects only the relevant few taxonomy cells, not PKB's full 87-problem corpus or CUDA docs.
- **Expose a firing-check tool call** to the agent mid-loop (roofline `U_i` + SASS grep), so it gets Hawkeye's "did the targeted optimization actually land" signal instead of only pass/fail correctness + wall-clock.
- **Persist a per-bucket workspace** across `kernelgen/generate_kernel_agent.py` runs so solved NVLink-bound problems' compositions are available when tackling the next NVLink-bound problem.

## Where the analogy strains

- Hawkeye's rows are *workload-agnostic by construction* — an MMA pattern for Hopper doesn't change based on which algorithm calls it, because the column axis (architecture) absorbs all the variation. PKB's rows don't have that luxury now that there's no second axis to absorb variation into: §6.2 shows the *same* symmetric-memory pull kernel for Hyena context-parallelism swings from 3.55× speedup at short sequence length to a 0.70× penalty at long sequence length, where bulk NCCL transfer wins instead. A PKB taxonomy cell may need to carry a size-regime condition ("use this pattern below N elements, fall back to NCCL above") baked into the cell itself, rather than getting to assume one fixed worked example generalizes across every problem size the way Hawkeye's architecture-keyed cells do.
- Hawkeye's own Discussion section is candid that it doesn't solve *composition* outright — on DeltaNet the agent "attempts the full stack but falls back to simpler implementations" reaching only 0.31× FLA. Expect the same ceiling on PKB's hardest tier (Table 4: 16 "end-to-end composites" — ring attention, MoE routing/dispatch) even with a well-built taxonomy; the biggest gains are more likely on the "layer fragments" and "transition kernels" tiers where Hawkeye's own results are strongest.
- The taxonomy doesn't eliminate expert effort, it relocates it: someone still has to hand-write and profile-verify each unit test correctly. For PKB that's the same order of magnitude as Hawkeye's per-architecture cost (10) — just ~7 kernels total instead of 10 kernels **per architecture**, since PKB doesn't need the architecture axis Hawkeye does.
