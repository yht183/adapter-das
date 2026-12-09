// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
//
// Gated delta-rule recurrence for Qwen-family GDN linear attention (gfx93x).
//
// Drop-in for the two shapes the serving stack asks of fla's
// `fused_sigmoid_gating_delta_rule_update`:
//
//   delta_rule_decode_kernel  T == 1 decode; pool state updated in place.
//   delta_rule_verify_kernel  draft chain (T = 1 + draft tokens); step 0 reads
//                             the pool slot, step t > 0 reloads its parent's
//                             cached scratch row, every step writes its own
//                             scratch row, and the pool is left alone.
//
// Why this shape: the triton kernel launches one 32-lane group per (batch, head,
// 32 v columns) and the recurrence is a chain of dependent loads, so at small
// batch most of the 80 CUs idle. Here one 32-lane group owns one (row, head, v)
// row of S and 8 lanes cooperate on its K axis; every thread holds one float4 of
// the row. K is contiguous in the state, so the row is read and written with
// float4 accesses and reduced with shuffles only: no shared-memory exchange for
// the state, no block barrier inside the recurrence. One CTA covers kGroups
// rows at once.
//
// The split only pays while there are few rows to go around (B * HV * V of
// them); the caller gates on that, and on K == 128 so the float4 path is the
// only one taken.

#ifndef HCU_ADAPTER_GDN_RECURRENT_HIP_H
#define HCU_ADAPTER_GDN_RECURRENT_HIP_H

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

namespace hcu_gdn {

constexpr int kGroups = 16;       // 32-lane groups per CTA (512 threads)
constexpr int kThreads = kGroups * 32;
constexpr int kVec = 4;           // k values per lane, one float4
constexpr int kTile = 32 * kVec;  // = 128, the widest K this kernel handles
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ float bf2f(__hip_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __hip_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

// dt_bias ships as fp32 or bf16 depending on the checkpoint; the flag is a
// uniform branch and costs nothing next to the state traffic.
__device__ __forceinline__ float dt_at(const void* p, int bf16, int head) {
    return bf16 ? bf2f(static_cast<const __hip_bfloat16*>(p)[head])
                : static_cast<const float*>(p)[head];
}

// Sum across the 32 lanes of the group and broadcast the result to all of them.
// gfx93x waves are 64 lanes wide; width=32 shuffles are confined to the right
// 32-lane segment, which is what keeps neighbouring groups independent.
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return __shfl(v, 0, 32);
}

// One CTA per (row, head, block of kGroups v rows). Group g owns v = block*16+g.
// T == 1 decode over the fla update contract: q/k/v as separate
// [1, B, heads, dim] tensors, a/b as [1, B, HV], state updated in place.
__global__ void __launch_bounds__(kThreads) delta_rule_decode_kernel(
    const __hip_bfloat16* __restrict__ q_base,     // [1, B, H, K] strided
    const __hip_bfloat16* __restrict__ k_base,
    const __hip_bfloat16* __restrict__ v_base,     // [1, B, HV, V] strided
    const float* __restrict__ A_log,               // [HV]
    const void* __restrict__ dt_bias,              // [HV], fp32 or bf16
    int dt_bf16,
    const __hip_bfloat16* __restrict__ a_gate,     // [1, B, HV] strided
    const __hip_bfloat16* __restrict__ b_gate,
    __hip_bfloat16* __restrict__ out,              // [1, B, HV, V] strided
    float* __restrict__ state,                     // [slots, HV, V, K]
    const int* __restrict__ state_idx,             // [B]
    int H, int HV, int K, int V,
    long long q_row, long long k_row, long long v_row,
    long long a_row, long long out_row,
    long long state_stride,
    float scale, int l2norm, int v_blocks) {
    const int block = blockIdx.x % v_blocks;
    const int head = (blockIdx.x / v_blocks) % HV;
    const int row = blockIdx.x / (v_blocks * HV);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 5;
    const int v = block * kGroups + grp;
    const bool live = (v < V);

    const int slot = state_idx[row];
    if (slot < 0) {
        // fla still computes for a parked slot but must not write through it;
        // its output for such a row is the zero state.
        if (live && lane == 0)
            out[(long long)row * out_row + (long long)head * V + v] = f2bf(0.0f);
        return;
    }

    // fla maps a v head to its q head as hv // (HV / H), not hv % H.
    const int kh = head / (HV / H);
    const __hip_bfloat16* qrow = q_base + (long long)row * q_row + (long long)kh * K;
    const __hip_bfloat16* krow = k_base + (long long)row * k_row + (long long)kh * K;

    // q/k are shared by every v row of this head; each group recomputes the l2
    // norms locally so the groups stay independent (the loads hit L2). With
    // K == kTile the row is exactly one float4 per lane, so both the packed
    // bf16 loads and the fp32 state access stay vectorised.
    const int kbase = lane * kVec;
    const bool exact = (K == kTile);
    float qv[kVec], kv[kVec];
    float qsq = 0.0f, ksq = 0.0f;
    if (exact) {
        const uint2 qraw = *reinterpret_cast<const uint2*>(qrow + kbase);
        const uint2 kraw = *reinterpret_cast<const uint2*>(krow + kbase);
        const __hip_bfloat162* q2 = reinterpret_cast<const __hip_bfloat162*>(&qraw);
        const __hip_bfloat162* k2 = reinterpret_cast<const __hip_bfloat162*>(&kraw);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            qv[2 * j] = bf2f(__low2bfloat16(q2[j]));
            qv[2 * j + 1] = bf2f(__high2bfloat16(q2[j]));
            kv[2 * j] = bf2f(__low2bfloat16(k2[j]));
            kv[2 * j + 1] = bf2f(__high2bfloat16(k2[j]));
        }
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            qsq += qv[j] * qv[j];
            ksq += kv[j] * kv[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            qv[j] = (kbase + j < K) ? bf2f(qrow[kbase + j]) : 0.0f;
            kv[j] = (kbase + j < K) ? bf2f(krow[kbase + j]) : 0.0f;
            qsq += qv[j] * qv[j];
            ksq += kv[j] * kv[j];
        }
    }
    const float nq = l2norm ? rsqrtf(group_sum(qsq) + 1e-6f) * scale : scale;
    const float nk = l2norm ? rsqrtf(group_sum(ksq) + 1e-6f) : 1.0f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        qv[j] *= nq;
        kv[j] *= nk;
    }

    const float av = bf2f(a_gate[(long long)row * a_row + head]) + dt_at(dt_bias, dt_bf16, head);
    const float sp = (av <= kSoftplusThreshold) ? log1pf(__expf(av)) : av;
    const float dec = __expf(-__expf(A_log[head]) * sp);
    // The fla update kernel keeps beta in fp32 (no bf16 round-trip); the packed
    // decode kernel rounds it. This entry point mirrors the update kernel.
    const float sig = 1.0f / (1.0f + __expf(-bf2f(b_gate[(long long)row * a_row + head])));

    float o = 0.0f;
    if (live) {
        float* S = state + (long long)slot * state_stride + (long long)head * V * K
                   + (long long)v * K + kbase;
        // Decay the row and keep it in registers; the delta update reuses it.
        float s[kVec];
        float kv_dot = 0.0f;
        if (exact) {
            const float4 sv = *reinterpret_cast<const float4*>(S);
            s[0] = sv.x * dec;
            s[1] = sv.y * dec;
            s[2] = sv.z * dec;
            s[3] = sv.w * dec;
#pragma unroll
            for (int j = 0; j < kVec; ++j) kv_dot += kv[j] * s[j];
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                s[j] = (kbase + j < K) ? S[j] * dec : 0.0f;
                kv_dot += kv[j] * s[j];
            }
        }
        kv_dot = group_sum(kv_dot);

        const float vin = bf2f(
            v_base[(long long)row * v_row + (long long)head * V + v]);
        const float e = (vin - kv_dot) * sig;

        float dot_q = 0.0f;
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            s[j] += kv[j] * e;
            dot_q += qv[j] * s[j];
        }
        if (exact) {
            *reinterpret_cast<float4*>(S) = make_float4(s[0], s[1], s[2], s[3]);
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j)
                if (kbase + j < K) S[j] = s[j];
        }
        o = group_sum(dot_q);
    }
    if (live && lane == 0)
        out[(long long)row * out_row + (long long)head * V + v] = f2bf(o);
}

// Speculative verify: one CTA per (sequence, head, v block) walks the candidate
// chain, so the same 8-way K split applies to every step. This mirrors the fla
// update kernel's verify path exactly:
//   * step 0 starts from the fp32 slot state, or from zeros when the slot is
//     parked at -1 (the reference computes through zeros rather than skipping);
//   * step t > 0 reloads its *parent's* cached state when a scratch row exists,
//     which is where a bf16 scratch buffer rounds the recurrence between steps;
//   * each step's post-update state is written to the scratch row;
//   * the pool state is left alone when update_state == 0 (speculative verify;
//     the caller commits it separately).
__global__ void __launch_bounds__(kThreads) delta_rule_verify_kernel(
    const __hip_bfloat16* __restrict__ q_base,
    const __hip_bfloat16* __restrict__ k_base,
    const __hip_bfloat16* __restrict__ v_base,
    const float* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    int dt_bf16,
    const __hip_bfloat16* __restrict__ a_gate,
    const __hip_bfloat16* __restrict__ b_gate,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ state,
    const int* __restrict__ state_idx,
    void* __restrict__ scratch,
    const int* __restrict__ scratch_idx,
    const int* __restrict__ parent,
    const int* __restrict__ cu,
    int H, int HV, int K, int V,
    long long tok_q, long long tok_v, long long tok_a, long long tok_o,
    long long state_stride,
    long long scratch_row, long long scratch_step,
    long long parent_tok,
    float scale, int l2norm, int scratch_bf16, int update_state, int v_blocks) {
    const int block = blockIdx.x % v_blocks;
    const int head = (blockIdx.x / v_blocks) % HV;
    const int row = blockIdx.x / (v_blocks * HV);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 5;
    const int v = block * kGroups + grp;
    const bool live = (v < V);

    const int kh = head / (HV / H);
    const int kbase = lane * kVec;
    const bool exact = (K == kTile);

    const int bos = cu[row];
    const int steps = cu[row + 1] - bos;

    const int slot = state_idx[row];
    const int srow = (scratch_idx != nullptr) ? scratch_idx[row] : -1;

    float* S = state + (long long)(slot >= 0 ? slot : 0) * state_stride
               + (long long)head * V * K + (long long)v * K + kbase;

    const int escale = scratch_bf16 ? 2 : 4;
    char* sbase = static_cast<char*>(scratch)
                  + (long long)head * V * K * escale
                  + (long long)v * K * escale;

    // Per-v-row state carried across steps (and used when there is no scratch).
    float s[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j) s[j] = 0.0f;

    if (live && slot >= 0) {
        if (exact) {
            const float4 sv = *reinterpret_cast<const float4*>(S);
            s[0] = sv.x;
            s[1] = sv.y;
            s[2] = sv.z;
            s[3] = sv.w;
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j)
                if (kbase + j < K) s[j] = S[j];
        }
    }

    __shared__ float sh_q[kTile];
    __shared__ float sh_k[kTile];
    __shared__ float sh_n[2];

    for (int t = 0; t < steps; ++t) {
        // Reload the parent's cached state, when the reference would.
        if (t > 0 && srow >= 0 && parent != nullptr && live) {
            const int pt = parent[(long long)t * parent_tok];
            char* base = sbase + (long long)srow * scratch_row
                         + (long long)pt * scratch_step
                         + (long long)kbase * escale;
            if (scratch_bf16) {
                const __hip_bfloat162* p2 = reinterpret_cast<const __hip_bfloat162*>(base);
#pragma unroll
                for (int j = 0; j < kVec / 2; ++j) {
                    s[2 * j] = bf2f(__low2bfloat16(p2[j]));
                    s[2 * j + 1] = bf2f(__high2bfloat16(p2[j]));
                }
            } else {
                const float4 sv = *reinterpret_cast<const float4*>(base);
                s[0] = sv.x;
                s[1] = sv.y;
                s[2] = sv.z;
                s[3] = sv.w;
            }
        }

        // q/k of this candidate token: normalised once per CTA through shared,
        // so all 16 groups see the same fp32-normalised vector.
        const long long tok = (long long)(bos + t);
        if (tid < K) {
            sh_q[tid] = bf2f(q_base[tok * tok_q + (long long)kh * K + tid]);
            sh_k[tid] = bf2f(k_base[tok * tok_q + (long long)kh * K + tid]);
        }
        __syncthreads();
        if (tid == 0) {
            float tq = 0.0f, tk = 0.0f;
#pragma unroll 8
            for (int i = 0; i < kTile; ++i) {
                tq += sh_q[i] * sh_q[i];
                tk += sh_k[i] * sh_k[i];
            }
            sh_n[0] = (l2norm ? rsqrtf(tq + 1e-6f) : 1.0f) * scale;
            sh_n[1] = l2norm ? rsqrtf(tk + 1e-6f) : 1.0f;
        }
        __syncthreads();
        const float nq = sh_n[0];
        const float nk = sh_n[1];

        float qv[kVec], kv[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            qv[j] = sh_q[kbase + j] * nq;
            kv[j] = sh_k[kbase + j] * nk;
        }
        __syncthreads();  // sh_q/sh_k are rewritten by the next step

        const float av = bf2f(a_gate[tok * tok_a + head]) + dt_at(dt_bias, dt_bf16, head);
        const float sp = (av <= kSoftplusThreshold) ? log1pf(__expf(av)) : av;
        const float dec = __expf(-__expf(A_log[head]) * sp);
        const float sig = 1.0f / (1.0f + __expf(-bf2f(b_gate[tok * tok_a + head])));

        float o = 0.0f;
        if (live) {
            float kv_dot = 0.0f;
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                s[j] *= dec;
                kv_dot += kv[j] * s[j];
            }
            kv_dot = group_sum(kv_dot);

            const float vin = bf2f(v_base[tok * tok_v + (long long)head * V + v]);
            const float e = (vin - kv_dot) * sig;
            float dot_q = 0.0f;
#pragma unroll
            for (int j = 0; j < kVec; ++j) {
                s[j] += kv[j] * e;
                dot_q += qv[j] * s[j];
            }
            o = group_sum(dot_q);

            if (srow >= 0) {
                char* base = sbase + (long long)srow * scratch_row
                             + (long long)t * scratch_step
                             + (long long)kbase * escale;
                if (scratch_bf16) {
                    __hip_bfloat162* p2 = reinterpret_cast<__hip_bfloat162*>(base);
#pragma unroll
                    for (int j = 0; j < kVec / 2; ++j)
                        p2[j] = __halves2bfloat162(f2bf(s[2 * j]), f2bf(s[2 * j + 1]));
                } else {
                    *reinterpret_cast<float4*>(base) =
                        make_float4(s[0], s[1], s[2], s[3]);
                }
            }
        }
        if (live && lane == 0)
            out[tok * tok_o + (long long)head * V + v] = f2bf(o);
        __syncthreads();
    }

    if (update_state && live && slot >= 0) {
        if (exact) {
            *reinterpret_cast<float4*>(S) = make_float4(s[0], s[1], s[2], s[3]);
        } else {
#pragma unroll
            for (int j = 0; j < kVec; ++j)
                if (kbase + j < K) S[j] = s[j];
        }
    }
}

}  // namespace hcu_gdn

#endif  // HCU_ADAPTER_GDN_RECURRENT_HIP_H
