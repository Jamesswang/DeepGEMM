#pragma once

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/scheduler/mega_moe_fp4_tiles.cuh>

namespace deep_gemm {

// The last dispatch CTA releases all destination counts before notifying
// any peer. The staging bank stays live until scatter joins the EP group.
// Read the same per-owner workloads on every rank, including empty senders.
template <uint32_t Ranks>
__global__ void mega_moe_fp4_select_l1(layout::MegaMoESignals* signals, layout::SymBuffer<> peers,
                                       const uint32_t* even, const uint32_t* odd, uint32_t groups) {
    const uint32_t generation = comm::resolve_fused_round_generation(*signals);
    comm::rank_barrier<Ranks>(signals->dispatch_arrivals, generation);
    const auto* bank = (generation & 1u) ? odd : even;
    __shared__ uint32_t compact[Ranks], wide[Ranks];
    const uint32_t lane = threadIdx.x % 32;
    for (uint32_t owner = threadIdx.x / 32; owner < Ranks; owner += blockDim.x / 32) {
        const auto* counts = peers.map(bank, owner);
        sched::Fp4L1Rows tiles;
        if (groups % 4 == 0) {
            const uint32_t stride = groups / 4;
            for (uint32_t e = lane; e < stride; e += 32) {
                uint4 v{};
                #pragma unroll
                for (uint32_t sender = 0; sender < Ranks; ++sender) {
                    const auto x = __ldbl(reinterpret_cast<const uint4*>(counts) + sender * stride + e);
                    v.x += x.x;
                    v.y += x.y;
                    v.z += x.z;
                    v.w += x.w;
                }
                tiles.add(v.x);
                tiles.add(v.y);
                tiles.add(v.z);
                tiles.add(v.w);
            }
        } else {
            for (uint32_t expert = lane; expert < groups; expert += 32) {
                uint32_t rows = 0;
                for (uint32_t sender = 0; sender < Ranks; ++sender)
                    rows += __ldbl(counts + sender * groups + expert);
                tiles.add(rows);
            }
        }
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            tiles.compact += __shfl_down_sync(0xffffffffu, tiles.compact, step);
            tiles.wide += __shfl_down_sync(0xffffffffu, tiles.wide, step);
        }
        if (lane == 0) {
            compact[owner] = tiles.compact;
            wide[owner] = tiles.wide;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sched::Fp4L1Rows peak;
        for (uint32_t owner = 0; owner < Ranks; ++owner) {
            peak.compact = max(peak.compact, compact[owner]);
            peak.wide = max(peak.wide, wide[owner]);
        }
        __stbl(&signals->fp4_compact_l1, uint32_t(peak.prefer_compact()));
    }
}

template <uint32_t NumRanks>
__global__ void mega_moe_dispatch_sync(const layout::MegaMoESignals* signals) {
    const uint32_t generation = signals->preprocess_ready[0] & ~kPreprocessMetadataReadyBit;
    comm::rank_barrier<NumRanks>(signals->dispatch_arrivals, generation);
}

template <uint32_t NumRanks>
__global__ void mega_moe_scatter_sync(layout::MegaMoESignals* signals) {
    const uint32_t generation = signals->preprocess_ready[0] & ~kPreprocessMetadataReadyBit;
    __shared__ uint32_t mask[2];
    comm::rank_barrier<NumRanks, true>(signals->scatter_arrivals, generation, mask);
    if (threadIdx.x == 0)
        signals->scatter_writer_mask = (uint64_t(mask[1]) << 32) | mask[0];
}

}  // namespace deep_gemm
