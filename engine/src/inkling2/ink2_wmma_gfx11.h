// nvcuda::wmma subset for RDNA3 (gfx11, wave32), on __builtin_amdgcn_wmma_f32_16x16x16_f16_w32.
//
// strata-ink2's tensor-core kernels (kb_moe_gemm_tc, kb_attn_tc) are written against the CUDA fragment API. This header
// provides exactly the pieces they use, with the gfx11 WMMA lane layout, so the kernels stay unchanged and the CUDA
// build keeps using <mma.h> (see the #if in ink2_engine.cu).
//
// gfx11 wave32 layout of one 16x16x16 f16 -> f32 WMMA (verified against a CPU reference in inkling-rocm/tests):
//   A (16 x 16, row m, col k):  lane l holds row m = l % 16, k = 0..15  (lanes 16..31 repeat lanes 0..15)
//   B (16 x 16, row k, col n):  lane l holds col n = l % 16, k = 0..15  (lanes 16..31 repeat lanes 0..15)
//   C/D (16 x 16 f32):          lane l holds col n = l % 16 and rows m = 2 * i + (l / 16) for element i = 0..7
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace wmma {

struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };   // enumerators, as in nvcuda::wmma
struct matrix_a {};
struct matrix_b {};
struct accumulator {};

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 f16x16_a16 __attribute__((ext_vector_type(16), aligned(16)));   // smem / global rows are 16-byte aligned
typedef float    f32x8 __attribute__((ext_vector_type(8)));

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment;

// A operand, row-major source: lane = row, 16 consecutive k
template <class Layout>
struct fragment<matrix_a, 16, 16, 16, __half, Layout> {
    static constexpr int num_elements = 16;
    f16x16 x;
};

// B operand: lane = column n, 16 values along k
template <class Layout>
struct fragment<matrix_b, 16, 16, 16, __half, Layout> {
    static constexpr int num_elements = 16;
    f16x16 x;
};

template <>
struct fragment<accumulator, 16, 16, 16, float, void> {
    static constexpr int num_elements = 8;
    f32x8 x;
};

__device__ __forceinline__ void fill_fragment(fragment<accumulator, 16, 16, 16, float> & f, float v) {
#pragma unroll
    for (int i = 0; i < 8; ++i) f.x[i] = v;
}

// ---- loads ---------------------------------------------------------------------------------------------------------
// A row-major: element (m, k) at p[m * ld + k]
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __half, row_major> & f, const __half * p, unsigned ld) {
    f.x = *(const f16x16_a16 *) (p + (size_t) (threadIdx.x & 15) * ld);
}
// B column-major: element (k, n) at p[k + n * ld]  (k contiguous: same access as A row-major)
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, col_major> & f, const __half * p, unsigned ld) {
    f.x = *(const f16x16_a16 *) (p + (size_t) (threadIdx.x & 15) * ld);
}
// B row-major: element (k, n) at p[k * ld + n]  (strided gather along k)
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, row_major> & f, const __half * p, unsigned ld) {
    const int n = threadIdx.x & 15;
#pragma unroll
    for (int k = 0; k < 16; ++k) f.x[k] = *(const _Float16 *) (p + (size_t) k * ld + n);
}

// ---- store ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void store_matrix_sync(float * p, const fragment<accumulator, 16, 16, 16, float> & f, unsigned ld, layout_t) {
    const int lane = threadIdx.x & 31, col = lane & 15, hi = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[(size_t) (2 * i + hi) * ld + col] = f.x[i];
}

// ---- MMA -----------------------------------------------------------------------------------------------------------
template <class LA, class LB>
__device__ __forceinline__ void mma_sync(fragment<accumulator, 16, 16, 16, float> & d,
                                         const fragment<matrix_a, 16, 16, 16, __half, LA> & a,
                                         const fragment<matrix_b, 16, 16, 16, __half, LB> & b,
                                         const fragment<accumulator, 16, 16, 16, float> & c) {
#if defined(__GFX11__)
    d.x = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.x, b.x, c.x);
#else
    d = c;   // the engine's runtime device check keeps these kernels off other targets
#endif
}

}  // namespace wmma
