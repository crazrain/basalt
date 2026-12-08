// src/kernels/cuda/fp8_a8_ada.cu - see include/basalt/kernels/fp8_gemm.hpp, the Ada main build.
// The Blackwell product is NInfer's TMA GEMM on the block-scaled mma (fp8_gemm.cu, fp8_tma/fp8_gemm.cuh). Ada has the
// plain E4M3 mma (m16n8k32, sm_89) at full rate: the same products, fp32 accumulation over K in the same order, the
// two scales applied once at the end with rounded multiplies - the same bits. One CTA is 64 tokens x 64 rows, four
// consumer warps as 2 (tokens) x 2 (rows), each 32 x 32: 2 (m16) x 4 (n8) accumulators, the k loop in 128-value
// stages (cp.async, 128-byte rows XOR-swizzled so ldmatrix reads conflict-free), two stages in flight. SwiGLU and
// the shared expert's down ride the same tile: SwiGLU's CTA takes 64 gate rows and the matching 64 up rows, the
// down's epilogue folds the routed sum.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int BT = 64, BR = 64, BK = 128, ST = 2, NT = 128;   // tokens, rows, K per stage, stages, threads
constexpr int WTOK = BT / 2, WROW = BR / 2;                   // a warp's 32 tokens x 32 rows
constexpr int MT = WTOK / 16, MR = WROW / 8;                  // its mma tiles: 2 x 4
constexpr int X_BYTES = BT * BK, W_BYTES = BR * BK;

void fail(const char* what) {
    basalt::log::error("basalt", "prefill fp8 (Ada): %s", what);
    std::abort();
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
// a 128-byte row of BK E4M3 codes: eight 16-byte chunks, chunk c of row r lives at c ^ (r & 7)
__device__ __forceinline__ int swz(int row, int chunk) {
    return row * BK + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
// the B fragment of m16n8k32 wants n = lane/4, k = (lane%4)*4 + 0..3: a plain (non-transposed) x2 load of the
// row-major [n][k] tile at chunks c16, c16 + 1 gives b0 = k (lane%4)*4..+3, b1 = k 16 + (lane%4)*4..+3 exactly.
__device__ __forceinline__ void mma_e4m3(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one stage: x's 64 token rows and w's 64 (plain) or 128 (SwiGLU: gate rows then up rows) of BK codes; rows past
// the live range are zero-filled. A stage buffer is [x][w], the up rows land in the w half's second 64.
__device__ __forceinline__ void stage(char* buf, const uint8_t* x, const uint8_t* w, int tok0, int row0, int tokens,
                                      int k, int kb, int w_live, int up_row0) {
    const int tid = static_cast<int>(threadIdx.x);
    char* sx = buf;
    char* sw = buf + X_BYTES;
    const int64_t kbase = (int64_t) kb * BK;
    for (int i = tid; i < BT * (BK / 16); i += NT) {
        const int r = i / (BK / 16), c = i % (BK / 16);
        cp16(sx + swz(r, c), x + (int64_t) (tok0 + r) * k + kbase + c * 16, tok0 + r < tokens ? 16 : 0);
    }
    for (int i = tid; i < 2 * BR * (BK / 16); i += NT) {
        const int r = i / (BK / 16), c = i % (BK / 16);
        if (r >= w_live) break;
        const int src_row = r < BR ? row0 + r : up_row0 + (r - BR);
        cp16(sw + swz(r, c), w + (int64_t) src_row * k + kbase + c * 16, 16);
    }
}

// Plain: store (acc * x_scale) * w_scale. SwiGLU: the CTA's rows are 64 gate rows (row0) and 64 up rows
// (up_row0); store BF16(silu(gate) * up). SharedDown: store routed + beta * ((acc * x_scale) * w_scale).
struct EpPlain {
    float* y;
    const float* beta = nullptr;
    const float* routed = nullptr;
};
struct EpSwiGlu {
    uint16_t* y;
};

template <bool SwiGlu>
__device__ __forceinline__ void stage_all(char* smem, const uint8_t* x, const uint8_t* w, int tok0, int row0,
                                          int tokens, int k, int kb, int width) {
    stage(smem + (kb % ST) * (X_BYTES + 2 * W_BYTES), x, w, tok0, row0, tokens, k, kb, SwiGlu ? 2 * BR : BR,
          width + row0);
}

template <bool SwiGlu, bool SharedDown>
__global__ __launch_bounds__(NT) void fp8_a8_ada_kernel(const uint8_t* __restrict__ x, const float* __restrict__ xs,
                                                         const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
                                                         int rows, int k, int tokens, int width, float* __restrict__ y,
                                                         const float* __restrict__ beta,
                                                         const float* __restrict__ routed, uint16_t* __restrict__ yg) {
    extern __shared__ char smem[];
    constexpr int STAGE = X_BYTES + 2 * W_BYTES;
    float* sxs = reinterpret_cast<float*>(smem + ST * STAGE);
    __shared__ float swsf[2 * BR];  // [gate/plain rows 0..63][up rows 0..63]
    const int tok0 = static_cast<int>(blockIdx.x) * BT;
    const int row0 = static_cast<int>(blockIdx.y) * BR;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wt = warp & 1, wr = warp >> 1;                 // 2 token warps x 2 row warps
    const int nk = k / BK;

    for (int i = tid; i < BT; i += NT) sxs[i] = tok0 + i < tokens ? xs[tok0 + i] : 0.0f;
    for (int i = tid; i < (SwiGlu ? 2 * BR : BR); i += NT) {
        const int r = SwiGlu && i >= BR ? width + row0 + (i - BR) : row0 + i;
        swsf[i] = __bfloat162float(__ushort_as_bfloat16(ws[r]));
    }
    stage_all<SwiGlu>(smem, x, w, tok0, row0, tokens, k, 0, width);
    cp_commit();

    float acc[MT][MR][4], accu[MT][MR][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < MR; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[m][n][q] = 0.0f;
                accu[m][n][q] = 0.0f;
            }

    for (int kb = 0; kb < nk; ++kb) {
        if (kb + 1 < nk) stage_all<SwiGlu>(smem, x, w, tok0, row0, tokens, k, kb + 1, width);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        char* st = smem + (kb % ST) * STAGE;
        char* sx = st;
        char* sw = st + X_BYTES;
#pragma unroll
        for (int s = 0; s < BK / 32; ++s) {
            unsigned af[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int r = wt * WTOK + m * 16 + (lane & 15);   // A rows are the warp's tokens
                const int c16 = (s * 2) + (lane >> 4);       // two 16-byte chunks per k32
                ldmatrix_x4(af[m][0], af[m][1], af[m][2], af[m][3], smem_addr(sx + swz(r, c16)));
            }
#pragma unroll
            for (int n = 0; n < MR; ++n) {
                const int r = wr * WROW + n * 8 + (lane & 7);     // B rows are the warp's weight rows
                const int c16 = (s * 2) + ((lane >> 3) & 1);
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(sw + swz(r, c16)));
#pragma unroll
                for (int m = 0; m < MT; ++m) mma_e4m3(acc[m][n], af[m], b0, b1);
                if constexpr (SwiGlu) {
                    const int ru = WROW + wr * WROW + n * 8 + (lane & 7);
                    ldmatrix_x2(b0, b1, smem_addr(sw + swz(ru, c16)));
#pragma unroll
                    for (int m = 0; m < MT; ++m) mma_e4m3(accu[m][n], af[m], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // a thread's c0/c1 (c2/c3): two adjacent w rows of one token
    const int trow = lane >> 2, tcol = (lane & 3) * 2;
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int token = tok0 + wt * WTOK + m * 16 + half * 8 + trow;
            if (token >= tokens) continue;
            const float xsc = sxs[wt * WTOK + m * 16 + half * 8 + trow];
#pragma unroll
            for (int n = 0; n < MR; ++n) {
                const int row = row0 + wr * WROW + n * 8 + tcol;
                const float wsc0 = swsf[wr * WROW + n * 8 + tcol], wsc1 = swsf[wr * WROW + n * 8 + tcol + 1];
                const float v0 = acc[m][n][half * 2] * xsc * wsc0, v1 = acc[m][n][half * 2 + 1] * xsc * wsc1;
                if constexpr (SwiGlu) {
                    const float wu0 = swsf[BR + wr * WROW + n * 8 + tcol],
                                wu1 = swsf[BR + wr * WROW + n * 8 + tcol + 1];
                    const float u0 = accu[m][n][half * 2] * xsc * wu0, u1 = accu[m][n][half * 2 + 1] * xsc * wu1;
                    const float s0 = v0 / (1.0f + __expf(-v0)) * u0, s1 = v1 / (1.0f + __expf(-v1)) * u1;
                    *reinterpret_cast<__nv_bfloat162*>(yg + (int64_t) token * width + row) =
                        __floats2bfloat162_rn(s0, s1);
                } else if constexpr (SharedDown) {
                    const float b = beta[token];
                    const int64_t base = (int64_t) token * rows + row;
                    y[base] = (routed ? routed[base] : 0.0f) + b * v0;
                    y[base + 1] = (routed ? routed[base + 1] : 0.0f) + b * v1;
                } else if (y) {
                    const int64_t base = (int64_t) token * rows + row;
                    y[base] = v0;
                    y[base + 1] = v1;
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(yg + (int64_t) token * rows + row) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        fail("fp8 gemm: invalid operands");
    }
}

constexpr int SMEM_PLAIN = ST * (X_BYTES + 2 * W_BYTES) + BT * 4;

template <bool SwiGlu, bool SharedDown>
void launch(const Fp8A8Gemm& g, int rows, float* y, const float* beta, const float* routed, uint16_t* yg,
            cudaStream_t s) {
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(fp8_a8_ada_kernel<SwiGlu, SharedDown>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             SMEM_PLAIN);
        configured = true;
    }
    const int width = g.rows / 2;
    const dim3 grid((g.tokens + BT - 1) / BT, (SwiGlu ? width : rows) / BR);
    fp8_a8_ada_kernel<SwiGlu, SharedDown><<<grid, NT, SMEM_PLAIN, s>>>(g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k,
                                                                        g.tokens, width, y, beta, routed, yg);
    if (cudaGetLastError() != cudaSuccess) fail("fp8 gemm: launch");
}

// ninfer fp8_a8_quantize_kernel (fp8_gemm.cu): one CTA a token, amax / 448 as the token's scale, E4M3 saturated.
template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, int64_t pair);
template <>
__device__ __forceinline__ float2 load_pair<float>(const float* x, int64_t pair) {
    return reinterpret_cast<const float2*>(x)[pair];
}
template <>
__device__ __forceinline__ float2 load_pair<__nv_bfloat16>(const __nv_bfloat16* x, int64_t pair) {
    return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x)[pair]);
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair<In>(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair<In>(input, base + pair);
        output_pairs[pair] =
            __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales,
                          void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
}
void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    launch<false, false>(g, g.rows, nullptr, nullptr, nullptr, y, (cudaStream_t) stream);
}
void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    launch<false, false>(g, g.rows, y, nullptr, nullptr, nullptr, (cudaStream_t) stream);
}
void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    if (g.rows % 128 != 0) fail("fp8 swiglu: width not a multiple of 64");
    launch<true, false>(g, g.rows, nullptr, nullptr, nullptr, y, (cudaStream_t) stream);
}
void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    check(g);
    launch<false, true>(g, g.rows, y, beta, routed, nullptr, (cudaStream_t) stream);
}

}  // namespace basalt::kernels
