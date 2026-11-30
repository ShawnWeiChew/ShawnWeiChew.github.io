![Fused Kernels Logo](../assets/posts/fused-kernels/fused-kernels-post-image.jpeg)

> **TLDR**
> Looking for your next challenge after climbing the matmul ladder? Try your hand at implementing fused GEMM + Collective kernels for Blackwell!

## Motivation

In the push towards greater intelligence, frontier models are now so large that they no longer fit onto a single GPU. Moonshot AI's Kimi K3, for instance, has ~1.56TB of weights, requiring that it be split up across an entire node of 8 B300 devices, in a configuration known as tensor parallelism (TP).

To serve such a large model, these devices need to behave as if they were a single device, summing or broadcasting their individual activations through the use of networking collectives, in particular, all-gather, all-reduce and scatter-gather. Its best-known implementation is probably [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) (NVIDIA Collective Communications Library).

If these collectives are run naively before / after computation, we end up with a trace that looks like this:

![Trace where computation sits idle until communication finishes](../assets/posts/fused-kernels/naive-comp-comm-trace.png)

And the time cost of the operation is given by:

$$T_{\text{communication}} + T_{\text{computation}}$$

Ideally, we would like to hide most, if not all of our communication latency behind useful computation work, to achieve the following trace:

![Trace where communication and computation overlap](../assets/posts/fused-kernels/ideal-comp-comm-trace.png)

This allows us to bring the time cost down to something that looks more like:

$$\max(T_{\text{communication}}, T_{\text{computation}}) + T_{\text{sync}}$$

---

## Background Concepts

**Performant GEMMs**

As a quick recap, a performant GEMM's trace should look something like this:
![Pipelined GEMM trace with overlapping load, MMA and epilogue stages](../assets/posts/fused-kernels/gemm-pipeline.png)

> This writeup assumes knowledge of how to write a pipelined GEMM kernel. For the best reading experience, I would strongly recommend taking a look at the excellent resources available online before proceeding with this writeup

**P2P and multicast memory**

Within the same scale-up domain (devices linked by NVLink / NVSwitch), CUDA's virtual memory management API allows each device to to:

1. Read and write to a peer device's memory
2. Perform multicast operations (broadcast, reduce (add, min, max))

What makes this setup really neat is that multicast addresses can be aliased to the same memory addresses that cover the P2P region on each device. This allows us to access the same block of memory, through both P2P and multicast!

That was a mouthful, so here is a simple example of the `distributed_tensor` in action:

```python
### all code runs on device 0

# assume initialized to 0s
>> dist_tensor = DistributedTensor()

### access device 1's memory from device 0
>> dist_tensor.p2p_ptrs[device_1][0] = 42
>> dist_tensor
DistributedTensor([0])  # Device 0
DistributedTensor([42]) # Device 1

### perform a multicast from device 0
>> dist_tensor.mc_ptrs[0] = 43
>> dist_tensor
DistributedTensor([43]) # Device 0
DistributedTensor([43]) # Device 1
```

Having a means to access peer memory also creates an update to our memory hierarchy:
![memory-hierarchy](../assets/posts/fused-kernels/memory-hierarchy.jpeg)

An important note about peer memory is that its access speed is always limited by NVLink bandwidth, since peer memory is never cached in the accessing device's L2 cache. This will be relevant to one of our case studies later (AG-GEMM)!

> For more details on exactly how the VMM setup works, check out [this article](https://hazyresearch.stanford.edu/blog/2025-09-22-pgl) by the authors of ThunderKittens

---

## Comp-Comm Kernels

Now that we're done with the setup, we can finally move on to kernel design :D

To achieve the communication hiding that we mentioned earlier in this article, the key idea is to do work on a tile boundary, rather than a kernel boundary. In other words, this means that we start the next phase of work mid-computation / mid-communication, once we've finished processing a single tile.

The traces of the overlapping communication and the pipelined GEMM should look something like this:

![Pipelined GEMM trace with a communication stage ahead of the loads](../assets/posts/fused-kernels/fused-comm-gemm-pipeline.png)

**Synchronization and Signalling**

While data readiness was previously guaranteed by the kernel boundary (we know that comm kernel will always run to completion before comp kernel can run), performing work midway through computation / communication no longer provides us such guarantees, and we are now required to handle the completion signals ourselves.

Furthermore, unlike in the GEMM pipeline where the loads, MMAs and epilogues all only require intra-CTA synchronization, the networking collectives we perform may extend beyond the CTA boundary. For example, we might want 16 CTAs to respond to a single CTAs epilogue completion. We must therefore look beyond SMEM `mbarriers` and towards using flags in GMEM for synchronization.

**Cross device signalling**

Putting P2P + multicast memory and our previous discussion about GMEM based signalling, notice how we can also utilize a `distributed_tensor` for cross device signalling.

Roughly speaking, there are 2 types of signalling mechanisms that we can use:

1. Push-based signal
   ![Push-based signalling: peers do P2P release adds into Device 1, which does a local acquire read](../assets/posts/fused-kernels/push-based-signalling.png)
   - give signal by doing a P2P _atomic_ _release_ add into the `distributed_tensor`
   - target device checks signal by doing an _atomic_ _acquire_ read into its own copy of the `distributed_tensor`
2. Pull-based signal
   ![Pull-based signalling: each device writes locally, and a multimem min reduction collects the flags](../assets/posts/fused-kernels/pull-based-signalling.png)
   - each device does a local _atomic_ write upon completion
   - target device does a multimem reduction to collect the minimum value

**Ordering and scope of atomics in CUDA**

Notice how we made use of atomics in the previous section. In particular, every flag write / increment should be done with release semantics to guarantee that it is ordered after every write it is trying to signal, while every flag read should be done with acquire semantics to guarantee that no other operation that is meant to come after it would be reordered by the compiler.

Separate from ordering (`relaxed`, `acquire`, `release`), CUDA's atomics also allow us to specify a scope for the atomic, to prevent us from paying for more synchronization than we really need

2 scopes are of interest to us:

- `.gpu` guarantees the read / write will be seen in the local L2 cache
- `.sys` guarantees that the read / write will be seen from remote device's L2 cache

Putting this into practice for the push-based signal, we can come to the conclusion that the P2P adds require a `release.sys` store so that the write lands in the remote device's L2 memory, while the local read can be satisfied with a `acquire.gpu` load.

> While this is the general rule, there are quite a few edge cases that are relevant to signalling that can be taken advantage of to squeeze out more performance.
> Refer to [this](https://github.com/NVIDIA/cutlass/issues/3117) for a more detailed discussion of how to choose the right atomic scope for your operations in fused comp-comm kernels

**Communication Collectives**

To implement the necessary TP-related collectives, here is a breakdown of the 3 mechanisms available:

First, the Async Copy Engine (CE), which is invoked through calls to `cudaMemcpyAsync`

- Pros
  - CE-driven copies run on a separate hardware engine, freeing up SMs to perform the actual computation work
  - Achieve the highest copy bandwidth out of all the mechanisms
- Cons
  - Only work well for larger copies, due to higher hardware cost for CE setup
  - Unable to perform reduction operations

Next, we have Tensor Memory Accelerator (TMA) based operations

- Pros
  - More efficient than CE-driven copies for small message sizes
  - Also capable of performing reduce-store operations
  - Can potentially skip a local GMEM -> SMEM load or an SMEM -> local GMEM store
- Cons
  - Slightly lower throughput than CE
  - Using TMA-driven collectives may compete with GEMM portion of kernel for TMA bandwidth

Lastly, we have register operations

- Pros
  - Special instructions like `multimem.ld_reduce` can utilize NVSwitch SHARP (Scalable Hierarchical Aggregation and Reduction Protocol), which allows in-network reductions
- Cons
  - Lowest throughput
  - Uses SMs that could otherwise be spent on compute

Broadly speaking, I've found it helpful to think about the design space for a mechanism based on whether collective requires a reduction operation or not, and we can see this when we take a look at our 2 example collectives, which appear at the start and the end of the attention block for a model that has been deployed with a TP + EP (Tensor Parallel + Expert Parallel) configuration.

**Case Study 1: All-Gather**

![NCCL all-gather diagram](../assets/posts/fused-kernels/all-gather.png)

Since this does not require a reduction operation, we only have to decide between: (1) CE (2) TMA to perform the all-gather.

```python
### TMA-based all-gather
for peer in peers:
    if peer != self:
        tma_copy(
            smem, # NOTE: we try to skip the GMEM->SMEM load here
            dist_tensor[peer]
        )
        # we don't need a signal here since the copy completion produces its own TMA signal

    for tile in peer_slice:
        gemm() # this GEMM skips the initial GMEM->SMEM load
```

While I initially thought that this had potential due to its ability to skip a GMEM->SMEM load, this ultimately performed poorly because:

1. tiles that are reused from peer devices were not cached in local L2, unlike when we load from local HBM
2. we were also limited by the NVLink bandwidth, which is about 9x slower than HBM bandwidth

> On hindsight, this implementation does not do the TMA-based strategy justice.
> [TK's SM-specialized implementation](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/parallel/ag_gemm/ag_gemm_b200.cu#L89) does a better job at utilizing the TMA for all-gather by using smaller tile sizes and multicast stores instead of just P2P reads.

Looking at our other option:

```python
### CE-based peer-memory all-gather
for peer in peers:
    if peer != self:
        CE_copy(
            gmem,  # NOTE: we load the data into local HBM,
                   # so that the GEMM kernel can perform its
                   # TMA load faster
            dist_tensor[peer]
        )
        signal_copy_completion()

    for tile in peer_slice:
        gemm()
```

And this turned out to be the most performant for our warp-specialized design!

> As an implementation note, we also found that CE-based multicasts were more performant at smaller GEMM shapes
> My theory for why this is so is that at the smaller shapes, the cost of waiting for a single multicast was lower than the cost required to set up all the other subsequent CE copies

**Case Study 2: Reduce-Scatter**

![NCCL reduce-scatter diagram](../assets/posts/fused-kernels/reduce-scatter.png)

Since this requires a reduction operation, we have a choice between either: (1) TMA-driven reduce-scatter and (2) register-op driven reduce-scatter

Both seemed to have their merits, so I looked towards benchmarking different implementations to see which approach was more performant. Conveniently, TK implemented a [TMA-based version](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/parallel/gemm_rs/gemm_rs_b200.cu#L192) while cutlass has a [register-op version](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/python/CuTeDSL/cute/blackwell/kernel/distributed/distributed_gemm_reduce_scatter_blackwell.py#L295).

In my own testing, cutlass' register-driven reduce scatter was much more performant than TK's, and my 2 best guesses for why this was so was:

1. A register-based reduce-scatter, unlike the TMA-based reduce-scatter, did not compete with the GEMM portion of the kernel for TMA bandwidth
2. The register-based reduce-scatter offloads the reduction operation to the switch, while a TMA-based reduce scatter does not

The register-based reduce-scatter can be implemented like this

```python
### epilogue warp
for tile in matrix:
    epilogue()
    signal_gemm_tile_completion()

### reduce scatter warp:
for tile in matrix:
    target_flag_idx = blockIdx.x / ctas_per_completed_tile
    idx_within_group = blockIdx.x % ctas_per_completed_tile

    # reduce-scatter requires waiting for all devices to
    # complete their GMEM write
    while dist_barrier[target_flag_idx] != NUM_DEVICES_IN_SCALE_UP:
        pass

    # reduce-scatter
    # only handle the slice that belongs to this rank,
    # so we can avoid a P2P store later
    multimem_ld_reduce(tmp, tile[idx_within_group])
    store(tile[idx_within_group], tmp)
```

> Unlike for the AG-GEMM workload, GEMM-RS requires that the GEMM complete before the communication happens. The main ideas remain the same though

> Through our profiling, we realized that the time taken for our GEMM-RS kernel was bound the latency of the RS operation
> Splitting the work among more CTAs (through the use of the `ctas_per_completed_tile`, as advised by [cutlass](https://github.com/NVIDIA/cutlass/blob/5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee/examples/python/CuTeDSL/cute/blackwell/kernel/distributed/distributed_gemm_reduce_scatter_blackwell.py#L124)) helps to cut down the latency of the RS that each CTA does, by reducing the number of bytes it has to wait for in flight

---

## Epilogue

**Performance of fused kernels**

As expected, fused kernels run **much** faster than their serially run counterparts (cuBLAS + NCCL). Here are some results I've obtained across different sequence lengths! (The links to PRs also provide comparisons against other kernel libraries)

1. [**AG-GEMM**](https://github.com/uccl-project/mKernel/pull/41), using N = 6288, K = 7168

|     M | cuBLAS+NCCL (TFLOP/s) | mKernel (TFLOP/s) |            Speedup |
| ----: | --------------------: | ----------------: | -----------------: |
|  2048 |               1030.87 |           1125.07 |  **1.09x (+9.1%)** |
|  4096 |               1042.72 |           1427.67 | **1.37x (+36.9%)** |
|  8192 |               1182.35 |           1562.96 | **1.32x (+32.2%)** |
| 16384 |               1204.65 |           1565.35 | **1.30x (+29.9%)** |
| 32768 |               1162.65 |           1438.34 | **1.24x (+23.7%)** |

2. [**GEMM-RS**](https://github.com/uccl-project/mKernel/pull/48): using N = 7168, K = 1536

|     M | cuBLAS + NCCL (TFLOP/s) | mKernel (TFLOP/s) |            Speedup |
| ----: | ----------------------: | ----------------: | -----------------: |
|  2048 |                  384.21 |            630.21 | **1.64x (+64.0%)** |
|  4096 |                  460.15 |            778.11 | **1.69x (+69.1%)** |
|  8192 |                  595.39 |            920.05 | **1.55x (+54.5%)** |
| 16384 |                  647.76 |           1000.06 | **1.54x (+54.4%)** |
| 32768 |                  669.05 |           1045.28 | **1.56x (+56.2%)** |

**Ramblings**

On choosing between warp-specialization (have every single SM handle both comp and comm) and sm-specialization (split into comp and comm SMs), it is my belief that the introduction of the `tcgen05` instruction (which can be issued by a single warp, rather than a warpgroup) and tensor memory (which reduces the number of registers required for a GEMM) have greatly favored warp-specialized kernels, especially those that aim to achieve high throughput within the scale-up domain.

The strategies and techniques in this article only cover the scale-up domain. To learn how to scale the kernels to the scale-out (cross node RDMA) domain, check out [mKernel](https://github.com/uccl-project/mKernel)'s delightful hopper kernels!

In terms of kernel fusion, we've only scratched the surface. I do think a natural progression from these fused GEMM + Collective kernels are Megakernels, which fuse an entire model's forward pass into the same kernel.

Another potential follow-up to this would be to integrate these fused kernels into inference engines, and measure the throughput improvements we can get from kernel fusion. Things are looking great, since a vLLM maintainer managed to get up to [~8% higher throughput](https://github.com/vllm-project/vllm/pull/52079) just from fusing GEMM+RS in Kimi K3.

Whew! That was a lot to go through and if you've read till the end, I'm really honored that you read all the way here :)))

This post includes lots of technical details, and I've tried to explain them as best as I understand them. Please reach out to me if you've spotted any errors, I'd very much like to learn from them as well!

**Acknowledgements**

Many thanks to the UCCL maintainers, for their patient guidance and mentorship.

**Sources (that you should check out too)**

1. https://hazyresearch.stanford.edu/blog/2025-11-17-pk
2. https://hazyresearch.stanford.edu/blog/2025-11-17-fluffy-kittens
3. https://hazyresearch.stanford.edu/blog/2025-09-22-pgl
4. https://github.com/vllm-project/vllm/pull/54151
5. https://github.com/vllm-project/vllm/pull/52079
6. https://uccl-project.github.io/posts/mkernel/
7. https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/cute/blackwell/kernel/distributed
8. https://github.com/HazyResearch/ThunderKittens/tree/main/kernels/parallel
9. https://github.com/NVIDIA/cutlass/issues/3117
10. https://blog.aisafetyatucla.org/2025/02/17/memory-model.html
11. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html
