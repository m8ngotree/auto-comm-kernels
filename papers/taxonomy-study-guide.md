# Study guide: the 7 taxonomy rows

Self-contained per-row packets — context + real code (pulled from the Hawkeye/PKB papers and PKB's `reference/54_ring_attention.py`) + questions to ask — meant to be pasted into a separate chat (plain Claude, not Claude Code) so studying the concepts doesn't burn Claude Code usage. See [`applying-hawkeye-to-pkb.md`](applying-hawkeye-to-pkb.md) for how these 7 rows were derived.

**Suggested order:** Row 1 first (covers the CUDA/multi-GPU basics — UVA, symmetric memory, thread indexing — every other row assumes). Save Rows 5 and 6 for last; they're the least documented and most advanced.

---

## Row 1 — Symmetric-buffer P2P setup & lifecycle

**Context to paste:** *"I'm learning how PyTorch's symmetric memory API lets one GPU's CUDA kernel read another GPU's memory directly via a raw pointer, instead of going through NCCL. Here's the reference example I'm studying — walk me through it."*

```python
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from utils.cuda_helpers import compile_cuda_extension

CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__global__ void symmetric_add_kernel(
    const float* __restrict__ local_data,
    const float* __restrict__ remote_data,
    float* __restrict__ out,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = local_data[idx] + remote_data[idx];
    }
}

void symmetric_add_f32(torch::Tensor local, int64_t remote_ptr, torch::Tensor out, int64_t n) {
    const int threads = 256;
    const int blocks = (int)((n + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const float* remote = reinterpret_cast<const float*>(static_cast<uintptr_t>(remote_ptr));
    symmetric_add_kernel<<<blocks, threads, 0, stream>>>(
        local.data_ptr<float>(), remote, out.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("symmetric_add_f32", &symmetric_add_f32, "UVA symmetric add");
}
'''

_symm_cache = None
def _get_symm_state(n, dtype, device):
    global _symm_cache
    if _symm_cache is not None:
        c = _symm_cache
        if c["n"] == n and c["dtype"] == dtype:
            return c["buf"], c["hdl"], c["out"]
    buf = symm_mem.empty(n, device=device, dtype=dtype)
    hdl = symm_mem.rendezvous(buf, dist.group.WORLD)
    out = torch.empty(n, device=device, dtype=dtype)
    _symm_cache = {"n": n, "dtype": dtype, "buf": buf, "hdl": hdl, "out": out}
    return buf, hdl, out

@torch.no_grad()
def solution(tensor: torch.Tensor) -> torch.Tensor:
    rank, peer = dist.get_rank(), 1 - dist.get_rank()
    n = tensor.numel()
    buf, hdl, out = _get_symm_state(n, tensor.dtype, tensor.device)
    buf.copy_(tensor.reshape(-1))
    hdl.barrier(channel=0)
    remote_ptr = int(hdl.buffer_ptrs[peer])
    # ... call compiled extension with remote_ptr ...
    return out.reshape_as(tensor)
```

**Ask:**
1. What is Unified Virtual Addressing, and why does it let `remote_ptr` be dereferenced inside a kernel as if it were local memory?
2. Walk through `symm_mem.empty()` → `rendezvous()` → `hdl.buffer_ptrs[peer]` step by step — what does each call actually set up?
3. Why is `hdl.barrier(channel=0)` needed *before* reading `remote_ptr` — what could go wrong without it? (This is really asking about cross-GPU memory visibility/ordering.)
4. Why is the buffer/handle cached (`_symm_cache`) instead of allocated fresh every call?
5. Explain `blockIdx.x`, `blockDim.x`, `threadIdx.x` and how `idx` ends up unique per thread across the whole grid — basic CUDA thread indexing, if needed.
6. What is `load_inline`/pybind11 doing here — how does a `.py` file end up calling compiled CUDA code?

---

## Row 2 — Gather/scatter pull-pattern via SM load/store

**Context:** *"This CUDA kernel replaces PyTorch's `all_to_all` with each thread directly computing which peer GPU + offset to read from, then pulling the data itself. Explain the pattern."*

```cuda
__global__ void ulysses_pull_kernel(
    const uint64_t* __restrict__ peer_ptrs,
    void* __restrict__ out_ptr,
    int64_t A, int64_t B, int64_t C, int64_t D, int64_t E_vec,
    int P, int my_rank, bool scatter_first, int64_t N_out_vec
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_out_vec) return;

    int64_t e = idx % E_vec;
    int64_t tmp = idx / E_vec;
    int64_t rank_j, in_idx;

    if (scatter_first) {
        // Output shape: [A, B/P, C, D*P, E_vec]
        int64_t d_out = tmp % (D * P); tmp /= (D * P);
        int64_t c = tmp % C; tmp /= C;
        int64_t b_out = tmp % (B / P);
        int64_t a = tmp / (B / P);

        rank_j = d_out / D;
        int64_t d_in = d_out % D;
        int64_t b_in = my_rank * (B / P) + b_out;
        in_idx = (((a * B + b_in) * C + c) * D + d_in) * E_vec + e;
    }
    // out[idx] = ((T*)peer_ptrs[rank_j])[in_idx]
}
```

**Ask:**
1. What's the conceptual difference between a "push" kernel (write into a peer's buffer) and a "pull" kernel (this one — read from a peer's buffer)? Which needs which synchronization guarantee?
2. Walk through the index decomposition — how does `idx` (a flat output position) get turned into `(rank_j, in_idx)` — a specific peer and a specific offset in that peer's buffer?
3. Why does replacing PyTorch's `all_to_all` (which does size-exchange + a data all-gather, two round trips) with this one kernel save time?
4. How do you guarantee `peer_ptrs[rank_j]` actually contains valid data by the time this thread reads it — what has to happen before this kernel launches?
5. Why is this pattern well-suited to `all_gather`/`reduce_scatter`-shaped problems specifically?

---

## Row 3 — Vectorized width selection

**Context:** *"This snippet dynamically picks the widest safe memory load width. Explain why this matters for GPU bandwidth."*

```cuda
// Dynamically use the widest memory instructions possible based on alignment
if (chunk_bytes % 16 == 0) {
    int64_t chunk_16 = chunk_bytes / 16;
    const uint4* src_16 = reinterpret_cast<const uint4*>(src);
    uint4* dst_16 = reinterpret_cast<uint4*>(dst_ptr);
    for (int64_t i = idx; i < chunk_16; i += stride) dst_16[i] = src_16[i];
} else if (chunk_bytes % 8 == 0) {
    int64_t chunk_8 = chunk_bytes / 8;
    const uint2* src_8 = reinterpret_cast<const uint2*>(src);
    uint2* dst_8 = reinterpret_cast<uint2*>(dst_ptr);
    for (int64_t i = idx; i < chunk_8; i += stride) dst_8[i] = src_8[i];
}
```

**Ask:**
1. What does "memory coalescing" mean, and why does a 128-bit (`uint4`) load move more bytes per instruction than four separate 32-bit loads?
2. Why check `chunk_bytes % 16 == 0` before using `uint4` — what happens if you cast a misaligned pointer to `uint4*` and dereference it?
3. What's `stride` doing in the loop — why do threads jump by `stride` instead of each handling one contiguous chunk?
4. Is there a real bandwidth ceiling this is chasing — how does this connect back to the 3.35 TB/s HBM number for H100?

---

## Row 4 — Ring/neighbor P2P exchange with double buffering

**Context:** *"This is PyTorch's ring-attention communication helper — a ring topology, pairwise send/recv with double buffering, not one collective call. Explain how it avoids deadlock and why it overlaps compute with communication."*

```python
class RingComm:
    def __init__(self, group):
        self._ops = []
        self._reqs = None
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.send_rank = dist.get_global_rank(group, (self.rank + 1) % self.world_size)
        self.recv_rank = dist.get_global_rank(group, (self.rank - 1) % self.world_size)

    def send_recv(self, to_send, recv_buf=None):
        buf = recv_buf if recv_buf is not None else torch.empty_like(to_send)
        self._ops.append(dist.P2POp(dist.isend, to_send, self.send_rank, group=self._group))
        self._ops.append(dist.P2POp(dist.irecv, buf, self.recv_rank, group=self._group))
        return buf

    def commit(self):
        self._reqs = dist.batch_isend_irecv(self._ops)

    def wait(self):
        for r in self._reqs: r.wait()
        self._reqs, self._ops = None, []

    def send_recv_kv(self, k, v):
        next_k = self.send_recv(k)
        next_v = self.send_recv(v)
        self.commit()
        return next_k, next_v

# usage loop:
for step in range(world_size):
    if step + 1 != world_size:
        next_k, next_v = comm.send_recv_kv(k, v)
    block_out, block_lse = local_attn(q, k, v)          # compute on CURRENT k,v
    out, lse = merge(out, lse, block_out, block_lse)
    if step + 1 != world_size:
        comm.wait()                                       # only now block on the transfer
        k, v = next_k, next_v                              # swap in next step's data
```

**Ask:**
1. Why does every rank send to `(rank+1) % world_size` and receive from `(rank-1) % world_size` — walk through what shape this traces for a 4-GPU ring.
2. Why must `isend` and `irecv` be batched together via `batch_isend_irecv` rather than calling a blocking `send()` then `recv()` sequentially — what deadlock does this avoid when every rank is doing this simultaneously?
3. Where's the actual compute/communication overlap in the usage loop — which line issues the transfer, and which line blocks on it? Why is there work (`local_attn`) in between?
4. What is "double buffering" here — why do we compute on `k, v` while `next_k, next_v` is already in flight, instead of waiting first?
5. How would this pattern change if you replaced the `dist.isend`/`irecv` calls with direct symmetric-memory pointer writes (bridging back to Row 1)?

---

## Row 5 — NVLS `multimem` in-switch reduction

No worked code exists in the papers read for this one — it's the most niche/advanced row. Go conceptual first, then ask Claude to derive syntax from documentation.

**Ask:**
1. What is NVSwitch, and how is it different from a plain point-to-point NVLink connection between two GPUs?
2. Explain "in-network compute" / SHARP (Scalable Hierarchical Aggregation and Reduction Protocol) — how can a network switch chip "add numbers" as data passes through it?
3. What is a *multicast memory address*, and how does an all-reduce using `multimem.ld_reduce`/`multimem.st` avoid the N-1 redundant reads-and-adds that a naive peer-to-peer all-reduce would need?
4. Ask Claude to look up (from its knowledge of the PTX ISA) the actual instruction signature for `multimem.ld_reduce.global.add` and show a minimal inline-`asm` invocation from a CUDA kernel — flag that this is genuinely obscure and worth double-checking against NVIDIA's PTX ISA reference doc.
5. Why would only ~0–12% of LLM-generated kernels (per the PKB paper's Figure 5) ever reach this instruction, compared to ~100% using plain SM load/store?

---

## Row 6 — TMA bulk-async orchestration with `mbarrier`

**Context:** *"This is a Hopper TMA (Tensor Memory Accelerator) tile-load wrapper — one thread issues an async bulk copy that runs in the background, tracked by a barrier object instead of blocking. Explain the mechanics, then explain what would have to change to use this for GPU-to-GPU transfer instead of HBM-to-shared-memory transfer within one GPU."*

```cuda
template<int col_group_elems = 64>
__device__ __forceinline__ void load(
    void* dst, void const* const src_tma_map, uint64_t* bar,
    int row_offset, int col_offset
) {
    uint64_t tma_ptr  = reinterpret_cast<uint64_t>(src_tma_map);
    uint32_t mbar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t dst_ptr  = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile(
        "cp.async.bulk.tensor.5d.shared::cluster.global.tile."
        "mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4, %5, 0, 0}], [%2];"
        :: "r"(dst_ptr), "l"(tma_ptr), "r"(mbar_ptr),
           "n"(0), "r"(row_offset), "r"(col_offset / col_group_elems)
        : "memory");
}
```

**Ask:**
1. What problem does TMA solve compared to a normal thread-issued load — why does "not consuming SM registers/threads" matter for overlapping compute with data movement?
2. What is a `CUtensorMap` (`src_tma_map` here), and what information does it encode about the source tensor's shape/layout?
3. What is an `mbarrier`, and how does `mbarrier::complete_tx::bytes` let other threads know the transfer is done without busy-polling?
4. Only *one thread* issues this instruction for the whole tile — why doesn't the whole warp need to participate, unlike a normal load?
5. This example moves data from global HBM into *local* shared memory. What would need to change to move data from a *peer GPU's* HBM into local shared memory instead — is that something TMA supports directly, or does it need to be paired with the symmetric-memory pointer from Row 1?

---

## Row 7 — Collective+compute fusion / stream overlap

**Context:** *"I want to understand how communication gets hidden behind independent compute on a GPU, at the level of CUDA streams — and how that's different from literally fusing the transfer instructions into the same kernel as the math."*

**Ask:**
1. What is a CUDA stream, and how does launching two kernels on two different streams let them execute concurrently on the same GPU?
2. What's a `cudaEvent`, and how do you make a compute kernel on stream B wait for a data-transfer kernel on stream A to finish a specific chunk, without blocking the entire GPU until *all* of A finishes?
3. Explain the difference between: (a) two separate kernels on two streams overlapping via the scheduler, vs. (b) one single kernel where the same threads do both the transfer instructions and the math — what are the tradeoffs (register pressure, code complexity, scheduling flexibility)?
4. Ask Claude to sketch, in pseudocode, a GEMM kernel that starts computing on the first tile of a matrix while an `all_gather` for the second tile is still in flight — this is the shape PKB calls out as its clearest example of the payoff (turning three separate host-launched steps — GEMM, NCCL all-gather, a copy — into one continuous overlapped timeline).
5. Why does kernel-launch overhead matter here — what's actually being saved by collapsing 3 separate host-launched operations into 1?
