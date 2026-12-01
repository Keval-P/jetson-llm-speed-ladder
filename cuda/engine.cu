// A small CUDA inference engine for Llama 3.2 and Gemma 3 (text) decoders, batch 1.
//
// Weights come from export_weights.py (FP16, or INT8 / INT4 weight-only with groups of 32).
// Prompts and outputs are token ids; tokenizing is done by the Python driver.
//
// The decode step can be run in several variants, each one adding one optimisation to the previous one:
//   naive  : one thread per output row in every matrix-vector product, every operation its own kernel
//   warp   : one warp per output row, neighbouring lanes read neighbouring weights (coalesced)
//   vec    : as warp, but every lane reads 16 bytes at a time
//   fused  : QKV in one product, RoPE + KV-cache write in one kernel, attention in one kernel,
//            gate/up + SwiGLU (GeGLU) in one product, residual add inside the product
//   graph  : the whole decode step (all layers, LM head and sampler) is one CUDA graph launch
//   splitk : attention split over the sequence (flash-decoding) and merged by a second kernel
//   multirow: every warp computes 4 output rows and reuses the activations it loaded for all of them, and
//            INT8 / INT4 weights are turned into floats with a byte-permute trick instead of int-to-float
//            conversion instructions (which run at a quarter of the FMA rate on this GPU)
//   dp4a   : INT8 / INT4 weights only. The activation vector is quantised to int8 in blocks of 32 before each
//            product and the dot products use the dp4a instruction (4 int8 multiply-adds in one instruction),
//            the scheme llama.cpp uses for its quantised matrix-vector products. FP16 weights keep multirow.
// The prompt (prefill) always runs through the same tensor-core GEMM path.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace nvcuda;

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

enum Fmt { F16 = 0, I8 = 1, I4 = 2 };
enum Variant { V_NAIVE = 0, V_WARP, V_VEC, V_FUSED, V_GRAPH, V_SPLITK, V_OPT, V_DP4A };
static const char* kVariantNames[] = {"naive", "warp", "vec", "fused", "graph", "splitk", "multirow", "dp4a"};
constexpr int GROUP = 32;
constexpr int SPLITS = 8;   // attention splits for flash-decoding
// output rows per warp in the multirow products (measured best on Orin Nano: 4 for FP16 / INT8, 8 for INT4)
template <int FMT>
struct MRRows { static constexpr int n = FMT == 2 ? 8 : 4; };

struct QW {             // a weight matrix [N, K], row-major (one output row = K contiguous inputs)
  const void* w = nullptr;
  const half* s = nullptr;  // scales [N, K/32] for int8 / int4
  int N = 0, K = 0;
  QW rows(int r0, int n) const {   // a slice of output rows
    QW q = *this;
    q.N = n;
    return q.with_offset(r0);
  }
  QW with_offset(int r0) const;
  int fmt = F16;
};
QW QW::with_offset(int r0) const {
  QW q = *this;
  if (fmt == F16) q.w = (const half*)w + (size_t)r0 * K;
  else if (fmt == I8) q.w = (const int8_t*)w + (size_t)r0 * K;
  else q.w = (const uint8_t*)w + (size_t)r0 * K / 2;
  if (s) q.s = s + (size_t)r0 * (K / GROUP);
  return q;
}

struct Config {
  int arch, dim, n_layers, n_heads, n_kv, head_dim, hidden, vocab, quant, group, window;
  float eps, embed_scale, attn_scale;
};

struct Layer {
  float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  float *post_attn_norm = nullptr, *post_ffn_norm = nullptr;
  QW wqkv, wo, wgu, wdown;
  int local = 0;
};

// ----------------------------------------------------------------------------------------------
// small helpers
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
// block-wide sum, blockDim.x multiple of 32, <= 1024
__device__ float block_sum(float v) {
  __shared__ float sh[32];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  int nw = blockDim.x >> 5;
  v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
  if (w == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  return sh[0];
}
__device__ float block_max(float v) {
  __shared__ float sh[32];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  int nw = blockDim.x >> 5;
  v = (threadIdx.x < nw) ? sh[threadIdx.x] : -INFINITY;
  if (w == 0) v = warp_max(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  return sh[0];
}
__device__ __forceinline__ float act_silu(float x) { return x / (1.f + __expf(-x)); }
__device__ __forceinline__ float act_gelu_tanh(float x) {
  const float c = 0.7978845608028654f;
  return 0.5f * x * (1.f + tanhf(c * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float act(float x, int gelu) { return gelu ? act_gelu_tanh(x) : act_silu(x); }

// ----------------------------------------------------------------------------------------------
// embedding, norms, elementwise

// h[y] = embedding row of tokens[pos + y] * scale
__global__ void embed_kernel(QW E, const int* tokens, const int* d_pos, float* h, float scale) {
  int y = blockIdx.x;
  int tok = tokens[*d_pos + y];
  int K = E.K;
  float* out = h + (size_t)y * K;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    float v;
    size_t i = (size_t)tok * K + k;
    if (E.fmt == F16) v = __half2float(((const half*)E.w)[i]);
    else {
      float sc = __half2float(E.s[i / GROUP]);
      if (E.fmt == I8) v = ((const int8_t*)E.w)[i] * sc;
      else {
        uint8_t b = ((const uint8_t*)E.w)[i / 2];
        v = (float)(((i & 1) ? (b >> 4) : (b & 15)) - 8) * sc;
      }
    }
    out[k] = v * scale;
  }
}

// out[y] = x[y] * rsqrt(mean(x^2) + eps) * w
__global__ void rmsnorm_kernel(const float* x, const float* w, float* out, int n, float eps) {
  const float* xr = x + (size_t)blockIdx.x * n;
  float* o = out + (size_t)blockIdx.x * n;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
  ss = block_sum(ss);
  float r = rsqrtf(ss / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = xr[i] * r * w[i];
}

// h[y] += rmsnorm(t[y]) * w   (Gemma's post-attention / post-feed-forward norm)
__global__ void norm_add_kernel(float* h, const float* t, const float* w, int n, float eps) {
  const float* tr = t + (size_t)blockIdx.x * n;
  float* hr = h + (size_t)blockIdx.x * n;
  float ss = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += tr[i] * tr[i];
  ss = block_sum(ss);
  float r = rsqrtf(ss / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] += tr[i] * r * w[i];
}

__global__ void add_kernel(float* h, const float* t, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] += t[i];
}

// hb[y][i] = act(gu[y][i]) * gu[y][H + i]
__global__ void act_mul_kernel(const float* gu, float* hb, int H, int M, int gelu) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= H * M) return;
  int y = i / H, j = i % H;
  const float* g = gu + (size_t)y * 2 * H;
  hb[i] = act(g[j], gelu) * g[H + j];
}

// ----------------------------------------------------------------------------------------------
// matrix-vector products for decode: out[n] (+)= sum_k W[n][k] * x[k]

// naive: one thread per row. Neighbouring threads read addresses K * 2 bytes apart.
__global__ void gemv_naive(QW W, const float* x, float* out, int add) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= W.N) return;
  const half* w = (const half*)W.w + (size_t)n * W.K;
  float acc = 0.f;
  for (int k = 0; k < W.K; k++) acc += __half2float(w[k]) * x[k];
  out[n] = add ? out[n] + acc : acc;
}

// warp: one warp per row, lanes read consecutive half2
__global__ void gemv_warp(QW W, const float* x, float* out, int add) {
  int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (n >= W.N) return;
  const half2* w = (const half2*)((const half*)W.w + (size_t)n * W.K);
  const float2* x2 = (const float2*)x;
  float acc = 0.f;
  for (int k = lane; k < W.K / 2; k += 32) {
    float2 f = __half22float2(w[k]);
    float2 xv = x2[k];
    acc += f.x * xv.x + f.y * xv.y;
  }
  acc = warp_sum(acc);
  if (lane == 0) out[n] = add ? out[n] + acc : acc;
}

// row dot products with 16-byte loads, one function per weight format
__device__ __forceinline__ float dot8_f16(uint4 u, const float* x) {
  const half2* h = (const half2*)&u;
  float4 a = *(const float4*)x, b = *(const float4*)(x + 4);
  float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]), f2 = __half22float2(h[2]),
         f3 = __half22float2(h[3]);
  return f0.x * a.x + f0.y * a.y + f1.x * a.z + f1.y * a.w + f2.x * b.x + f2.y * b.y + f3.x * b.z + f3.y * b.w;
}

__device__ __forceinline__ float row_dot_f16(const QW& W, int n, const float* x, int lane) {
  const half* w = (const half*)W.w + (size_t)n * W.K;
  float acc = 0.f;
#pragma unroll 4
  for (int k = lane * 8; k < W.K; k += 256) acc += dot8_f16(*(const uint4*)(w + k), x + k);
  return acc;
}

// int8: each lane reads 16 weights (half a group) per load, the warp reads 512 contiguous bytes
__device__ __forceinline__ float row_dot_i8(const QW& W, int n, const float* x, int lane) {
  const int8_t* w = (const int8_t*)W.w + (size_t)n * W.K;
  const half* s = W.s + (size_t)n * (W.K / GROUP);
  float acc = 0.f;
#pragma unroll 2
  for (int k = lane * 16; k < W.K; k += 512) {
    uint4 u = *(const uint4*)(w + k);
    const char4* c = (const char4*)&u;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float4 xv = *(const float4*)(x + k + 4 * j);
      a += c[j].x * xv.x + c[j].y * xv.y + c[j].z * xv.z + c[j].w * xv.w;
    }
    acc += a * __half2float(s[k / GROUP]);
  }
  return acc;
}

// int4: each lane reads one whole group (16 bytes = 32 weights) per load
__device__ __forceinline__ float row_dot_i4(const QW& W, int n, const float* x, int lane) {
  const uint8_t* w = (const uint8_t*)W.w + (size_t)n * W.K / 2;
  const half* s = W.s + (size_t)n * (W.K / GROUP);
  float acc = 0.f;
  const int G = W.K / GROUP;
#pragma unroll 2
  for (int g = lane; g < G; g += 32) {
    uint4 u = *(const uint4*)(w + g * 16);
    const uint32_t* q = (const uint32_t*)&u;
    const float* xg = x + g * GROUP;
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t v = q[j];
      float4 x0 = *(const float4*)(xg + 8 * j), x1 = *(const float4*)(xg + 8 * j + 4);
      a += (float)((int)(v & 15) - 8) * x0.x + (float)((int)((v >> 4) & 15) - 8) * x0.y +
           (float)((int)((v >> 8) & 15) - 8) * x0.z + (float)((int)((v >> 12) & 15) - 8) * x0.w +
           (float)((int)((v >> 16) & 15) - 8) * x1.x + (float)((int)((v >> 20) & 15) - 8) * x1.y +
           (float)((int)((v >> 24) & 15) - 8) * x1.z + (float)((int)(v >> 28) - 8) * x1.w;
    }
    acc += a * __half2float(s[g]);
  }
  return acc;
}

template <int FMT>
__device__ __forceinline__ float row_dot(const QW& W, int n, const float* x, int lane) {
  if (FMT == F16) return row_dot_f16(W, n, x, lane);
  if (FMT == I8) return row_dot_i8(W, n, x, lane);
  return row_dot_i4(W, n, x, lane);
}

template <int FMT>
__global__ void gemv_vec(QW W, const float* x, float* out, int add) {
  int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (n >= W.N) return;
  float acc = warp_sum(row_dot<FMT>(W, n, x, lane));
  if (lane == 0) out[n] = add ? out[n] + acc : acc;
}

// gate and up rows of the same output in one warp, activation applied before the store
template <int FMT>
__global__ void gemv_gate_up(QW W, const float* x, float* hb, int H, int gelu) {
  int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  int lane = threadIdx.x & 31;
  if (n >= H) return;
  float g = warp_sum(row_dot<FMT>(W, n, x, lane));
  float u = warp_sum(row_dot<FMT>(W, H + n, x, lane));
  if (lane == 0) hb[n] = act(g, gelu) * u;
}


// ---- multirow: R rows per warp, cheap dequantisation
// 0x4B0000XX read as a float is 8388608 + XX, so one byte-permute builds the float and one subtraction removes the
// offset: no I2F instruction.
__device__ __forceinline__ void i8x4_to_f(uint32_t v, float* f) {
  v ^= 0x80808080u;  // signed bytes -> unsigned with +128
#pragma unroll
  for (int i = 0; i < 4; i++) f[i] = __int_as_float(__byte_perm(v, 0x4B000000u, 0x7440 | i)) - 8388736.f;
}
__device__ __forceinline__ void u4x8_to_f(uint32_t v, float* f) {  // 8 nibbles, element 2i low / 2i+1 high of byte i
  uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __int_as_float(__byte_perm(lo, 0x4B000000u, 0x7440 | i)) - 8388616.f;
    f[2 * i + 1] = __int_as_float(__byte_perm(hi, 0x4B000000u, 0x7440 | i)) - 8388616.f;
  }
}

template <int FMT>
struct Chunk { static constexpr int n = FMT == F16 ? 8 : (FMT == I8 ? 16 : 32); };

// dot product of one chunk of row n (starting at column k) with the activations already in registers
template <int FMT>
__device__ __forceinline__ float chunk_dot(const QW& W, int n, int k, const float* xv) {
  const int K = W.K;
  float a = 0.f;
  if (FMT == F16) {
    uint4 u = __ldg((const uint4*)((const half*)W.w + (size_t)n * K + k));
    const half2* h = (const half2*)&u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float2 f = __half22float2(h[j]);
      a += f.x * xv[2 * j] + f.y * xv[2 * j + 1];
    }
    return a;
  } else if (FMT == I8) {
    uint4 u = __ldg((const uint4*)((const int8_t*)W.w + (size_t)n * K + k));
    float sc = __half2float(W.s[((size_t)n * K + k) / GROUP]);
    const uint32_t* q = (const uint32_t*)&u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float f[4];
      i8x4_to_f(q[j], f);
      a += f[0] * xv[4 * j] + f[1] * xv[4 * j + 1] + f[2] * xv[4 * j + 2] + f[3] * xv[4 * j + 3];
    }
    return a * sc;
  } else {
    uint4 u = __ldg((const uint4*)((const uint8_t*)W.w + ((size_t)n * K + k) / 2));
    float sc = __half2float(W.s[((size_t)n * K + k) / GROUP]);
    const uint32_t* q = (const uint32_t*)&u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float f[8];
      u4x8_to_f(q[j], f);
#pragma unroll
      for (int i = 0; i < 8; i++) a += f[i] * xv[8 * j + i];
    }
    return a * sc;
  }
}

// R output rows per warp. GU: rows are R/2 gate rows and the matching R/2 up rows, output act(gate) * up
template <int FMT, int R, bool GU>
__global__ void __launch_bounds__(128) gemv_multirow(QW W, const float* x, float* out, int add, int H, int gelu) {
  constexpr int CH = Chunk<FMT>::n;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nrows = GU ? H : W.N;
  const int per_warp = GU ? R / 2 : R;
  const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * per_warp;
  if (row0 >= nrows) return;
  int rows[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (GU) rows[r] = (r < R / 2) ? row0 + r : H + row0 + r - R / 2;
    else rows[r] = row0 + r;
  }
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.f;
  for (int k = lane * CH; k < W.K; k += 32 * CH) {
    float xv[CH];
#pragma unroll
    for (int i = 0; i < CH; i += 4) *(float4*)&xv[i] = *(const float4*)(x + k + i);
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] += chunk_dot<FMT>(W, min(rows[r], W.N - 1), k, xv);
  }
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = warp_sum(acc[r]);
  if (lane == 0) {
    if (GU) {
#pragma unroll
      for (int r = 0; r < R / 2; r++)
        if (row0 + r < H) out[row0 + r] = act(acc[r], gelu) * acc[r + R / 2];
    } else {
#pragma unroll
      for (int r = 0; r < R; r++)
        if (rows[r] < W.N) out[rows[r]] = add ? out[rows[r]] + acc[r] : acc[r];
    }
  }
}


// ---- dp4a: activations quantised to int8 in groups of 32 (scale = absmax / 127)
// For INT4 weights the bytes of each group of 8 are stored as x0 x2 x4 x6 | x1 x3 x5 x7 to match the nibble order.
__global__ void quantize_x_kernel(const float* x, int K, int8_t* xq, float* xd, int* xsum, int perm4) {
  int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (g >= K / GROUP) return;
  float v = x[g * GROUP + lane];
  float amax = warp_max(fabsf(v));
  float d = amax / 127.f;
  int q = d > 0.f ? __float2int_rn(v / d) : 0;
  int sum = (int)warp_sum((float)q);
  int pos = perm4 ? ((lane >> 3) * 8 + (lane & 1) * 4 + ((lane & 7) >> 1)) : lane;
  xq[g * GROUP + pos] = (int8_t)q;
  if (lane == 0) { xd[g] = d; xsum[g] = sum; }
}

template <int FMT, int R, bool GU>
__global__ void __launch_bounds__(128) gemv_dp4a(QW W, const int8_t* xq, const float* xd, const int* xsum, float* out,
                                                 int add, int H, int gelu) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nrows = GU ? H : W.N;
  const int per_warp = GU ? R / 2 : R;
  const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * per_warp;
  if (row0 >= nrows) return;
  int rows[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int n = GU ? ((r < R / 2) ? row0 + r : H + row0 + r - R / 2) : row0 + r;
    rows[r] = min(n, W.N - 1);
  }
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.f;
  const int G = W.K / GROUP;
  for (int g = lane; g < G; g += 32) {
    uint4 xa = *(const uint4*)(xq + g * GROUP), xb2 = *(const uint4*)(xq + g * GROUP + 16);
    const int xw[8] = {(int)xa.x, (int)xa.y, (int)xa.z, (int)xa.w, (int)xb2.x, (int)xb2.y, (int)xb2.z, (int)xb2.w};
    const float d = xd[g];
    const int sx = xsum[g];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const size_t e = (size_t)rows[r] * W.K + g * GROUP;
      const float ws = __half2float(W.s[e / GROUP]);
      int s = 0;
      if (FMT == I8) {
        uint4 a = __ldg((const uint4*)((const int8_t*)W.w + e)), b = __ldg((const uint4*)((const int8_t*)W.w + e + 16));
        s = __dp4a((int)a.x, xw[0], s); s = __dp4a((int)a.y, xw[1], s);
        s = __dp4a((int)a.z, xw[2], s); s = __dp4a((int)a.w, xw[3], s);
        s = __dp4a((int)b.x, xw[4], s); s = __dp4a((int)b.y, xw[5], s);
        s = __dp4a((int)b.z, xw[6], s); s = __dp4a((int)b.w, xw[7], s);
        acc[r] += ws * d * (float)s;
      } else {
        uint4 u = __ldg((const uint4*)((const uint8_t*)W.w + e / 2));
        const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          s = __dp4a((int)(q[j] & 0x0F0F0F0Fu), xw[2 * j], s);
          s = __dp4a((int)((q[j] >> 4) & 0x0F0F0F0Fu), xw[2 * j + 1], s);
        }
        acc[r] += ws * d * (float)(s - 8 * sx);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = warp_sum(acc[r]);
  if (lane == 0) {
    if (GU) {
#pragma unroll
      for (int r = 0; r < R / 2; r++)
        if (row0 + r < H) out[row0 + r] = act(acc[r], gelu) * acc[r + R / 2];
    } else {
#pragma unroll
      for (int r = 0; r < R; r++)
        if (row0 + r < W.N) out[row0 + r] = add ? out[row0 + r] + acc[r] : acc[r];
    }
  }
}

// ----------------------------------------------------------------------------------------------
// tensor-core GEMM for the prompt: C[M][N] (+)= X[M][K] * W[N][K]^T, X in float, converted to half on load
constexpr int BM = 64, BN = 64, BK = 32, LDS = BK + 8, LDC = BN + 4;

template <int FMT>
__global__ void __launch_bounds__(128) gemm_kernel(const float* X, QW W, float* C, int M, int add) {
  __shared__ __align__(32) half Xs[BM][LDS];
  __shared__ __align__(32) half Ws[BN][LDS];
  __shared__ __align__(32) float Cs[BM][LDC];
  const int K = W.K, N = W.N;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.f);
  const int r = tid >> 1, c = (tid & 1) * 16;
  for (int k0 = 0; k0 < K; k0 += BK) {
    {  // X tile
      int m = m0 + r;
      if (m < M) {
        const float* xp = X + (size_t)m * K + k0 + c;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
          float4 v = *(const float4*)(xp + i);
          Xs[r][c + i] = __float2half(v.x);
          Xs[r][c + i + 1] = __float2half(v.y);
          Xs[r][c + i + 2] = __float2half(v.z);
          Xs[r][c + i + 3] = __float2half(v.w);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) Xs[r][c + i] = __float2half(0.f);
      }
    }
    {  // W tile, dequantised into half
      int n = n0 + r;
      if (n < N) {
        size_t off = (size_t)n * K + k0 + c;
        if (FMT == F16) {
          const uint4* p = (const uint4*)((const half*)W.w + off);
          *(uint4*)&Ws[r][c] = p[0];
          *(uint4*)&Ws[r][c + 8] = p[1];
        } else {
          float sc = __half2float(W.s[off / GROUP]);
          if (FMT == I8) {
            uint4 u = *(const uint4*)((const int8_t*)W.w + off);
            const int8_t* b = (const int8_t*)&u;
#pragma unroll
            for (int i = 0; i < 16; i++) Ws[r][c + i] = __float2half(b[i] * sc);
          } else {
            uint2 u = *(const uint2*)((const uint8_t*)W.w + off / 2);
            const uint8_t* b = (const uint8_t*)&u;
#pragma unroll
            for (int i = 0; i < 8; i++) {
              Ws[r][c + 2 * i] = __float2half((float)((b[i] & 15) - 8) * sc);
              Ws[r][c + 2 * i + 1] = __float2half((float)((b[i] >> 4) - 8) * sc);
            }
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) Ws[r][c + i] = __float2half(0.f);
      }
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[2];
#pragma unroll
      for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], &Xs[wm + 16 * i][kk], LDS);
#pragma unroll
      for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &Ws[wn + 16 * j][kk], LDS);
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
      wmma::store_matrix_sync(&Cs[wm + 16 * i][wn + 16 * j], acc[i][j], LDC, wmma::mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < BM * BN; idx += 128) {
    int rr = idx / BN, cc = idx % BN;
    int m = m0 + rr, n = n0 + cc;
    if (m < M && n < N) {
      float* p = C + (size_t)m * N + n;
      *p = add ? *p + Cs[rr][cc] : Cs[rr][cc];
    }
  }
}

// ----------------------------------------------------------------------------------------------
// RoPE (rotate-half convention of the Hugging Face checkpoints), optional per-head RMSNorm (Gemma)

__device__ __forceinline__ void norm_rope_head(float* v, int hd, const float* nw, float eps, const float* inv_freq,
                                               int pos, float* red) {
  // one block (hd/2 threads) per head
  int i = threadIdx.x;
  float a = v[i], b = v[i + hd / 2];
  if (nw) {
    float ss = a * a + b * b;
    ss = warp_sum(ss);
    if (hd / 2 > 32) {
      if ((i & 31) == 0) red[i >> 5] = ss;
      __syncthreads();
      ss = 0.f;
      for (int j = 0; j < hd / 64; j++) ss += red[j];
    }
    float rr = rsqrtf(ss / hd + eps);
    a = a * rr * nw[i];
    b = b * rr * nw[i + hd / 2];
  }
  float s, c;
  sincosf((float)pos * inv_freq[i], &s, &c);
  v[i] = a * c - b * s;
  v[i + hd / 2] = b * c + a * s;
}

// unfused: RoPE on nheads heads of one projection output (q or k), in place. grid (nheads, M)
__global__ void rope_kernel(float* x, int stride, int hd, const float* nw, float eps, const float* inv_freq,
                            const int* d_pos) {
  __shared__ float red[8];
  int y = blockIdx.y, pos = *d_pos + y;
  norm_rope_head(x + (size_t)y * stride + blockIdx.x * hd, hd, nw, eps, inv_freq, pos, red);
}

// unfused: copy k and v of token y into the cache. grid (n_kv, M), block hd
__global__ void kv_store_kernel(const float* k, const float* v, int stride, half* kc, half* vc, int hd, int max_seq,
                                const int* d_pos) {
  int y = blockIdx.y, h = blockIdx.x, pos = *d_pos + y;
  size_t o = ((size_t)h * max_seq + pos) * hd + threadIdx.x;
  kc[o] = __float2half(k[(size_t)y * stride + h * hd + threadIdx.x]);
  vc[o] = __float2half(v[(size_t)y * stride + h * hd + threadIdx.x]);
}

// fused: q heads get RoPE in place, k heads get RoPE and go to the cache, v heads go to the cache. grid (nh+2nkv, M)
__global__ void qkv_rope_cache_kernel(float* qkv, int nh, int nkv, int hd, const float* qn, const float* kn, float eps,
                                      const float* inv_freq, half* kc, half* vc, int max_seq, const int* d_pos) {
  __shared__ float red[8];
  int y = blockIdx.y, pos = *d_pos + y, b = blockIdx.x;
  float* row = qkv + (size_t)y * (nh + 2 * nkv) * hd;
  if (b < nh) {
    norm_rope_head(row + b * hd, hd, qn, eps, inv_freq, pos, red);
  } else if (b < nh + nkv) {
    int h = b - nh;
    float* v = row + (nh + h) * hd;
    norm_rope_head(v, hd, kn, eps, inv_freq, pos, red);
    __syncthreads();
    size_t o = ((size_t)h * max_seq + pos) * hd;
    int i = threadIdx.x;
    kc[o + i] = __float2half(v[i]);
    kc[o + i + hd / 2] = __float2half(v[i + hd / 2]);
  } else {
    int h = b - nh - nkv;
    const float* v = row + (nh + nkv + h) * hd;
    size_t o = ((size_t)h * max_seq + pos) * hd;
    int i = threadIdx.x;
    vc[o + i] = __float2half(v[i]);
    vc[o + i + hd / 2] = __float2half(v[i + hd / 2]);
  }
}

// ----------------------------------------------------------------------------------------------
// attention over the KV cache

struct AttnArgs {
  const float* q;   // [M][q_stride], head h at h*hd
  int q_stride;
  const half *kc, *vc;  // [nkv][max_seq][hd]
  float* out;           // [M][nh*hd]
  int nh, nkv, hd, max_seq, window;
  float scale;
  const int* d_pos;
};

__device__ __forceinline__ void attn_range(const AttnArgs& a, int y, int& pos, int& start) {
  pos = *a.d_pos + y;
  start = (a.window > 0) ? max(0, pos - a.window + 1) : 0;
}

// unfused, step 1: scores[h][t] = q . k_t * scale   (one thread per key, the naive way)
__global__ void attn_scores_kernel(AttnArgs a, float* scores) {
  int h = blockIdx.x, kvh = h / (a.nh / a.nkv);
  int pos, start;
  attn_range(a, 0, pos, start);
  const float* q = a.q + h * a.hd;
  for (int t = start + threadIdx.x; t <= pos; t += blockDim.x) {
    const half* k = a.kc + ((size_t)kvh * a.max_seq + t) * a.hd;
    float s = 0.f;
    for (int d = 0; d < a.hd; d++) s += q[d] * __half2float(k[d]);
    scores[(size_t)h * a.max_seq + t] = s * a.scale;
  }
}
// unfused, step 2: softmax over the valid range
__global__ void attn_softmax_kernel(AttnArgs a, float* scores) {
  int h = blockIdx.x, pos, start;
  attn_range(a, 0, pos, start);
  float* s = scores + (size_t)h * a.max_seq;
  float m = -INFINITY;
  for (int t = start + threadIdx.x; t <= pos; t += blockDim.x) m = fmaxf(m, s[t]);
  m = block_max(m);
  float sum = 0.f;
  for (int t = start + threadIdx.x; t <= pos; t += blockDim.x) {
    float e = __expf(s[t] - m);
    s[t] = e;
    sum += e;
  }
  sum = block_sum(sum);
  for (int t = start + threadIdx.x; t <= pos; t += blockDim.x) s[t] /= sum;
}
// unfused, step 3: out = sum_t p_t v_t. block = hd threads
__global__ void attn_av_kernel(AttnArgs a, const float* scores) {
  int h = blockIdx.x, kvh = h / (a.nh / a.nkv), d = threadIdx.x, pos, start;
  attn_range(a, 0, pos, start);
  const float* s = scores + (size_t)h * a.max_seq;
  float acc = 0.f;
  for (int t = start; t <= pos; t++) acc += s[t] * __half2float(a.vc[((size_t)kvh * a.max_seq + t) * a.hd + d]);
  a.out[h * a.hd + d] = acc;
}

// fused: one block per (head, token): scores in shared memory, softmax, weighted sum of V. block 128
__global__ void attn_fused_kernel(AttnArgs a) {
  extern __shared__ float sm[];  // [hd] q, then [T] scores, then [4*hd] partial outputs
  int h = blockIdx.x, y = blockIdx.y, kvh = h / (a.nh / a.nkv);
  int pos, start;
  attn_range(a, y, pos, start);
  int T = pos - start + 1;
  float* qs = sm;
  float* s = sm + a.hd;
  const float* q = a.q + (size_t)y * a.q_stride + h * a.hd;
  for (int d = threadIdx.x; d < a.hd; d += blockDim.x) qs[d] = q[d] * a.scale;
  __syncthreads();
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const half* kbase = a.kc + ((size_t)kvh * a.max_seq + start) * a.hd;
  for (int t = w; t < T; t += nw) {
    const half2* k = (const half2*)(kbase + (size_t)t * a.hd);
    float acc = 0.f;
    for (int d = lane; d < a.hd / 2; d += 32) {
      float2 kv = __half22float2(k[d]);
      acc += qs[2 * d] * kv.x + qs[2 * d + 1] * kv.y;
    }
    acc = warp_sum(acc);
    if (lane == 0) s[t] = acc;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int t = threadIdx.x; t < T; t += blockDim.x) m = fmaxf(m, s[t]);
  m = block_max(m);
  float sum = 0.f;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    float e = __expf(s[t] - m);
    s[t] = e;
    sum += e;
  }
  sum = block_sum(sum);
  // weighted sum of V: threads split into groups over t, each thread one output dim (pairs for hd > 128)
  float* part = s + T;
  int groups = blockDim.x / min(a.hd, (int)blockDim.x);
  int per = blockDim.x / groups;  // threads per group
  int g = threadIdx.x / per, d0 = threadIdx.x % per;
  const half* vbase = a.vc + ((size_t)kvh * a.max_seq + start) * a.hd;
  for (int d = d0; d < a.hd; d += per) {
    float acc = 0.f;
    for (int t = g; t < T; t += groups) acc += s[t] * __half2float(vbase[(size_t)t * a.hd + d]);
    part[g * a.hd + d] = acc;
  }
  __syncthreads();
  float inv = 1.f / sum;
  for (int d = threadIdx.x; d < a.hd; d += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < groups; j++) acc += part[j * a.hd + d];
    a.out[(size_t)y * a.nh * a.hd + h * a.hd + d] = acc * inv;
  }
}

// flash-decoding: grid (nh, SPLITS); every block handles one slice of the keys and writes (max, sum, out[hd])
__global__ void attn_split_kernel(AttnArgs a, float* part) {
  extern __shared__ float sm[];
  int h = blockIdx.x, sp = blockIdx.y, kvh = h / (a.nh / a.nkv);
  int pos, start;
  attn_range(a, 0, pos, start);
  int T = pos - start + 1;
  int chunk = (T + SPLITS - 1) / SPLITS;
  int t0 = sp * chunk, t1 = min(T, t0 + chunk);
  float* res = part + ((size_t)h * SPLITS + sp) * (a.hd + 2);
  if (t0 >= t1) {
    if (threadIdx.x == 0) { res[0] = -INFINITY; res[1] = 0.f; }
    return;
  }
  int n = t1 - t0;
  float* qs = sm;
  float* s = sm + a.hd;
  const float* q = a.q + h * a.hd;
  for (int d = threadIdx.x; d < a.hd; d += blockDim.x) qs[d] = q[d] * a.scale;
  __syncthreads();
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const half* kbase = a.kc + ((size_t)kvh * a.max_seq + start + t0) * a.hd;
  for (int t = w; t < n; t += nw) {
    const half2* k = (const half2*)(kbase + (size_t)t * a.hd);
    float acc = 0.f;
    for (int d = lane; d < a.hd / 2; d += 32) {
      float2 kv = __half22float2(k[d]);
      acc += qs[2 * d] * kv.x + qs[2 * d + 1] * kv.y;
    }
    acc = warp_sum(acc);
    if (lane == 0) s[t] = acc;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int t = threadIdx.x; t < n; t += blockDim.x) m = fmaxf(m, s[t]);
  m = block_max(m);
  float sum = 0.f;
  for (int t = threadIdx.x; t < n; t += blockDim.x) {
    float e = __expf(s[t] - m);
    s[t] = e;
    sum += e;
  }
  sum = block_sum(sum);
  float* pp = s + n;
  int groups = blockDim.x / min(a.hd, (int)blockDim.x);
  int per = blockDim.x / groups;
  int g = threadIdx.x / per, d0 = threadIdx.x % per;
  const half* vbase = a.vc + ((size_t)kvh * a.max_seq + start + t0) * a.hd;
  for (int d = d0; d < a.hd; d += per) {
    float acc = 0.f;
    for (int t = g; t < n; t += groups) acc += s[t] * __half2float(vbase[(size_t)t * a.hd + d]);
    pp[g * a.hd + d] = acc;
  }
  __syncthreads();
  for (int d = threadIdx.x; d < a.hd; d += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < groups; j++) acc += pp[j * a.hd + d];
    res[2 + d] = acc;
  }
  if (threadIdx.x == 0) { res[0] = m; res[1] = sum; }
}
__global__ void attn_merge_kernel(AttnArgs a, const float* part) {
  int h = blockIdx.x;
  const float* r = part + (size_t)h * SPLITS * (a.hd + 2);
  float M = -INFINITY;
  for (int sp = 0; sp < SPLITS; sp++) M = fmaxf(M, r[sp * (a.hd + 2)]);
  float L = 0.f;
  for (int sp = 0; sp < SPLITS; sp++) {
    float m = r[sp * (a.hd + 2)];
    if (m > -INFINITY) L += __expf(m - M) * r[sp * (a.hd + 2) + 1];
  }
  for (int d = threadIdx.x; d < a.hd; d += blockDim.x) {
    float acc = 0.f;
    for (int sp = 0; sp < SPLITS; sp++) {
      float m = r[sp * (a.hd + 2)];
      if (m > -INFINITY) acc += __expf(m - M) * r[sp * (a.hd + 2) + 2 + d];
    }
    a.out[h * a.hd + d] = acc / L;
  }
}

// ----------------------------------------------------------------------------------------------
// sampler: greedy argmax, or temperature sampling with the Gumbel-max trick. Writes tokens[pos+1], advances pos.
__device__ __forceinline__ float uniform_hash(uint64_t seed, uint32_t pos, uint32_t i) {
  uint64_t z = seed ^ ((uint64_t)pos << 32 | i);
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  return ((z >> 40) + 0.5f) * (1.0f / 16777216.0f);
}
__global__ void sample_kernel(const float* logits, int V, float temp, uint64_t seed, int* tokens, int* d_pos,
                              int advance) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  int pos = *d_pos + advance - 1;  // position of the last processed token
  float best = -INFINITY;
  int idx = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float v = logits[i];
    if (temp > 0.f) v = v / temp - __logf(-__logf(uniform_hash(seed, pos, i)));
    if (v > best || (v == best && i < idx)) { best = v; idx = i; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffff, best, o);
    int oi = __shfl_xor_sync(0xffffffff, idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) { bv[w] = best; bi[w] = idx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int j = 1; j < (int)(blockDim.x >> 5); j++)
      if (bv[j] > best || (bv[j] == best && bi[j] < idx)) { best = bv[j]; idx = bi[j]; }
    tokens[pos + 1] = idx;
    *d_pos = pos + 1;
  }
}

// negative log-likelihood of targets for rows of logits (perplexity)
__global__ void nll_kernel(const float* logits, int V, const int* targets, float* nll) {
  const float* l = logits + (size_t)blockIdx.x * V;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < V; i += blockDim.x) m = fmaxf(m, l[i]);
  m = block_max(m);
  float s = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) s += __expf(l[i] - m);
  s = block_sum(s);
  if (threadIdx.x == 0) nll[blockIdx.x] = logf(s) + m - l[targets[blockIdx.x]];
}

// ----------------------------------------------------------------------------------------------
// host side

struct Engine {
  Config c;
  std::vector<Layer> L;
  QW emb;
  float *final_norm, *inv_g, *inv_l;
  int max_seq, max_m;
  // activations
  float *h, *xb, *qkv, *att, *gu, *hb, *tmp, *logits, *part, *scores, *nll;
  half *kc, *vc;
  int *tokens, *d_pos, *targets;
  int8_t* xq;  // quantised activations for dp4a
  float* xd;
  int* xsum;
  int* h_tok;  // pinned
  cudaStream_t st;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t gexec = nullptr;
  int variant = V_SPLITK;
  void* dev_weights = nullptr;
  size_t weight_bytes = 0;
  int qdim() const { return (c.n_heads + 2 * c.n_kv) * c.head_dim; }
  size_t kv_layer() const { return (size_t)c.n_kv * max_seq * c.head_dim; }

  void load(const char* path, int ctx, int prompt_max) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat sb;
    fstat(fd, &sb);
    size_t size = sb.st_size;
    const uint8_t* base = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    const int32_t* hi = (const int32_t*)base;
    const float* hf = (const float*)base;
    if (hi[0] != 0x4C4C4D57) { fprintf(stderr, "bad magic\n"); exit(1); }
    c = {hi[2], hi[3], hi[4], hi[5], hi[6], hi[7], hi[8], hi[9], hi[10], hi[11], hi[12], hf[13], hf[14], hf[15]};
    // the weights go to the GPU in one allocation, with the same 64-byte aligned layout as the file
    weight_bytes = size;
    CK(cudaMalloc(&dev_weights, size));
    const size_t chunk = 64 << 20;
    for (size_t o = 0; o < size; o += chunk) {
      size_t n = std::min(chunk, size - o);
      CK(cudaMemcpy((uint8_t*)dev_weights + o, base + o, n, cudaMemcpyHostToDevice));
      madvise((void*)((uintptr_t)(base + o) & ~(uintptr_t)4095), n, MADV_DONTNEED);
    }
    size_t off = 256;
    auto take = [&](size_t bytes) -> uint8_t* {
      off = (off + 63) & ~(size_t)63;
      uint8_t* p = (uint8_t*)dev_weights + off;
      off += bytes;
      return p;
    };
    auto f32 = [&](size_t n) { return (float*)take(n * 4); };
    auto weight = [&](int N, int K) {
      QW q;
      q.N = N; q.K = K; q.fmt = c.quant;
      if (c.quant == F16) q.w = take((size_t)N * K * 2);
      else if (c.quant == I8) { q.w = take((size_t)N * K); q.s = (const half*)take((size_t)N * K / GROUP * 2); }
      else { q.w = take((size_t)N * K / 2); q.s = (const half*)take((size_t)N * K / GROUP * 2); }
      return q;
    };
    int hd = c.head_dim;
    inv_g = f32(hd / 2);
    inv_l = f32(hd / 2);
    std::vector<int> local(c.n_layers);
    {
      off = (off + 63) & ~(size_t)63;
      memcpy(local.data(), base + off, c.n_layers * 4);
      take(c.n_layers * 4);
    }
    emb = weight(c.vocab, c.dim);
    final_norm = f32(c.dim);
    L.resize(c.n_layers);
    for (int i = 0; i < c.n_layers; i++) {
      Layer& l = L[i];
      l.local = local[i];
      l.attn_norm = f32(c.dim);
      if (c.arch == 1) {
        l.q_norm = f32(hd);
        l.k_norm = f32(hd);
        l.post_attn_norm = f32(c.dim);
        l.post_ffn_norm = f32(c.dim);
      }
      l.ffn_norm = f32(c.dim);
      l.wqkv = weight(qdim(), c.dim);
      l.wo = weight(c.dim, c.n_heads * hd);
      l.wgu = weight(2 * c.hidden, c.dim);
      l.wdown = weight(c.dim, c.hidden);
    }
    off = (off + 63) & ~(size_t)63;
    if (off != size) { fprintf(stderr, "size mismatch: parsed %zu, file %zu\n", off, size); exit(1); }
    munmap((void*)base, size);
    close(fd);

    max_seq = ctx;
    max_m = std::max(prompt_max, 64);
    int wide = std::max(std::max(c.dim, c.n_heads * hd), qdim());
    CK(cudaMalloc(&h, (size_t)max_m * c.dim * 4));
    CK(cudaMalloc(&xb, (size_t)max_m * wide * 4));
    CK(cudaMalloc(&qkv, (size_t)max_m * qdim() * 4));
    CK(cudaMalloc(&att, (size_t)max_m * c.n_heads * hd * 4));
    CK(cudaMalloc(&gu, (size_t)max_m * 2 * c.hidden * 4));
    CK(cudaMalloc(&hb, (size_t)max_m * c.hidden * 4));
    CK(cudaMalloc(&tmp, (size_t)max_m * c.dim * 4));
    CK(cudaMalloc(&logits, (size_t)64 * c.vocab * 4));
    CK(cudaMalloc(&part, (size_t)c.n_heads * SPLITS * (hd + 2) * 4));
    CK(cudaMalloc(&scores, (size_t)c.n_heads * max_seq * 4));
    CK(cudaMalloc(&nll, 64 * 4));
    CK(cudaMalloc(&kc, kv_layer() * c.n_layers * 2));
    CK(cudaMalloc(&vc, kv_layer() * c.n_layers * 2));
    CK(cudaMalloc(&tokens, (max_seq + 1) * 4));
    CK(cudaMalloc(&targets, max_m * 4));
    CK(cudaMalloc(&d_pos, 4));
    int kmax = std::max(wide, c.hidden);
    CK(cudaMalloc(&xq, kmax));
    CK(cudaMalloc(&xd, kmax / GROUP * 4));
    CK(cudaMalloc(&xsum, kmax / GROUP * 4));
    CK(cudaMallocHost(&h_tok, 4));
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  }

  // ---- launch helpers
  void quantize_x(const float* x, int K, int fmt) {
    quantize_x_kernel<<<(K / GROUP + 7) / 8, 256, 0, st>>>(x, K, xq, xd, xsum, fmt == I4);
  }
  // GU: W holds [gate; up], output act(gate) * up for H rows
  template <bool GU>
  void gemv_fast(const QW& W, const float* x, float* out, bool add, int H, int gelu) {
    const int n = GU ? H : W.N;
    if (variant >= V_DP4A && W.fmt != F16) {
      quantize_x(x, W.K, W.fmt);
      if (W.fmt == I8) {
        constexpr int R = MRRows<I8>::n, P = GU ? R / 2 : R;
        gemv_dp4a<I8, R, GU><<<(n + 4 * P - 1) / (4 * P), 128, 0, st>>>(W, xq, xd, xsum, out, add, H, gelu);
      } else {
        constexpr int R = MRRows<I4>::n, P = GU ? R / 2 : R;
        gemv_dp4a<I4, R, GU><<<(n + 4 * P - 1) / (4 * P), 128, 0, st>>>(W, xq, xd, xsum, out, add, H, gelu);
      }
      return;
    }
    if (W.fmt == F16) {
      constexpr int R = MRRows<F16>::n, P = GU ? R / 2 : R;
      gemv_multirow<F16, R, GU><<<(n + 4 * P - 1) / (4 * P), 128, 0, st>>>(W, x, out, add, H, gelu);
    } else if (W.fmt == I8) {
      constexpr int R = MRRows<I8>::n, P = GU ? R / 2 : R;
      gemv_multirow<I8, R, GU><<<(n + 4 * P - 1) / (4 * P), 128, 0, st>>>(W, x, out, add, H, gelu);
    } else {
      constexpr int R = MRRows<I4>::n, P = GU ? R / 2 : R;
      gemv_multirow<I4, R, GU><<<(n + 4 * P - 1) / (4 * P), 128, 0, st>>>(W, x, out, add, H, gelu);
    }
  }
  void gemv(const QW& W, const float* x, float* out, bool add) {
    if (variant >= V_OPT) {
      gemv_fast<false>(W, x, out, add, 0, 0);
    } else if (variant == V_NAIVE && W.fmt == F16) {
      gemv_naive<<<(W.N + 127) / 128, 128, 0, st>>>(W, x, out, add);
    } else if (variant == V_WARP && W.fmt == F16) {
      gemv_warp<<<(W.N + 7) / 8, 256, 0, st>>>(W, x, out, add);
    } else {
      if (W.fmt == F16) gemv_vec<F16><<<(W.N + 7) / 8, 256, 0, st>>>(W, x, out, add);
      else if (W.fmt == I8) gemv_vec<I8><<<(W.N + 7) / 8, 256, 0, st>>>(W, x, out, add);
      else gemv_vec<I4><<<(W.N + 7) / 8, 256, 0, st>>>(W, x, out, add);
    }
  }
  void gemm(const QW& W, const float* X, float* C, int M, bool add) {
    dim3 g((W.N + BN - 1) / BN, (M + BM - 1) / BM);
    if (W.fmt == F16) gemm_kernel<F16><<<g, 128, 0, st>>>(X, W, C, M, add);
    else if (W.fmt == I8) gemm_kernel<I8><<<g, 128, 0, st>>>(X, W, C, M, add);
    else gemm_kernel<I4><<<g, 128, 0, st>>>(X, W, C, M, add);
  }
  // product for M rows: GEMV when M == 1, tensor-core GEMM otherwise
  void mm(const QW& W, const float* X, float* C, int M, bool add) {
    if (M == 1) gemv(W, X, C, add);
    else gemm(W, X, C, M, add);
  }
  AttnArgs attn_args(int l) {
    AttnArgs a;
    a.q = qkv; a.q_stride = qdim(); a.kc = kc + kv_layer() * l; a.vc = vc + kv_layer() * l; a.out = att;
    a.nh = c.n_heads; a.nkv = c.n_kv; a.hd = c.head_dim; a.max_seq = max_seq;
    a.window = L[l].local ? c.window : 0; a.scale = c.attn_scale; a.d_pos = d_pos;
    return a;
  }

  // one forward pass over M tokens starting at *d_pos (tokens already in place). Leaves logits of the last token
  // (or of all rows when all_rows is set, in slices handled by the caller) and advances *d_pos by M.
  void forward(int M, bool sample = true, float temp = 0.f, uint64_t seed = 0) {
    const int hd = c.head_dim, nh = c.n_heads, nkv = c.n_kv, D = c.dim, H = c.hidden;
    const bool gemma = c.arch == 1;
    const bool fused = M > 1 || variant >= V_FUSED;
    embed_kernel<<<M, 256, 0, st>>>(emb, tokens, d_pos, h, c.embed_scale);
    for (int li = 0; li < c.n_layers; li++) {
      Layer& l = L[li];
      const float* inv = l.local ? inv_l : inv_g;
      half* kcl = kc + kv_layer() * li;
      half* vcl = vc + kv_layer() * li;
      rmsnorm_kernel<<<M, 256, 0, st>>>(h, l.attn_norm, xb, D, c.eps);
      AttnArgs a = attn_args(li);
      if (fused) {
        mm(l.wqkv, xb, qkv, M, false);
        qkv_rope_cache_kernel<<<dim3(nh + 2 * nkv, M), hd / 2, 0, st>>>(qkv, nh, nkv, hd, l.q_norm, l.k_norm, c.eps,
                                                                        inv, kcl, vcl, max_seq, d_pos);
      } else {
        // separate q, k and v products (row slices of the same matrix), separate RoPE and cache kernels
        gemv(l.wqkv.rows(0, nh * hd), xb, qkv, false);
        gemv(l.wqkv.rows(nh * hd, nkv * hd), xb, qkv + nh * hd, false);
        gemv(l.wqkv.rows((nh + nkv) * hd, nkv * hd), xb, qkv + (nh + nkv) * hd, false);
        rope_kernel<<<dim3(nh, 1), hd / 2, 0, st>>>(qkv, qdim(), hd, l.q_norm, c.eps, inv, d_pos);
        rope_kernel<<<dim3(nkv, 1), hd / 2, 0, st>>>(qkv + nh * hd, qdim(), hd, l.k_norm, c.eps, inv, d_pos);
        kv_store_kernel<<<dim3(nkv, 1), hd, 0, st>>>(qkv + nh * hd, qkv + (nh + nkv) * hd, qdim(), kcl, vcl, hd,
                                                     max_seq, d_pos);
      }
      if (M == 1 && variant >= V_SPLITK) {
        size_t smem = (hd + max_seq / SPLITS + 2 + 4 * hd) * 4;
        attn_split_kernel<<<dim3(nh, SPLITS), 128, smem, st>>>(a, part);
        attn_merge_kernel<<<nh, hd, 0, st>>>(a, part);
      } else if (fused) {
        size_t smem = (hd + max_seq + 4 * hd) * 4;
        attn_fused_kernel<<<dim3(nh, M), 128, smem, st>>>(a);
      } else {
        attn_scores_kernel<<<nh, 128, 0, st>>>(a, scores);
        attn_softmax_kernel<<<nh, 256, 0, st>>>(a, scores);
        attn_av_kernel<<<nh, hd, 0, st>>>(a, scores);
      }
      // output projection and residual
      if (gemma) {
        mm(l.wo, att, tmp, M, false);
        norm_add_kernel<<<M, 256, 0, st>>>(h, tmp, l.post_attn_norm, D, c.eps);
      } else if (fused) {
        mm(l.wo, att, h, M, true);
      } else {
        gemv(l.wo, att, tmp, false);
        add_kernel<<<(D + 255) / 256, 256, 0, st>>>(h, tmp, D);
      }
      // feed-forward
      rmsnorm_kernel<<<M, 256, 0, st>>>(h, l.ffn_norm, xb, D, c.eps);
      if (M > 1) {
        gemm(l.wgu, xb, gu, M, false);
        act_mul_kernel<<<(H * M + 255) / 256, 256, 0, st>>>(gu, hb, H, M, gemma);
      } else if (variant >= V_OPT) {
        gemv_fast<true>(l.wgu, xb, hb, false, H, gemma);
      } else if (fused) {
        if (l.wgu.fmt == F16) gemv_gate_up<F16><<<(H + 7) / 8, 256, 0, st>>>(l.wgu, xb, hb, H, gemma);
        else if (l.wgu.fmt == I8) gemv_gate_up<I8><<<(H + 7) / 8, 256, 0, st>>>(l.wgu, xb, hb, H, gemma);
        else gemv_gate_up<I4><<<(H + 7) / 8, 256, 0, st>>>(l.wgu, xb, hb, H, gemma);
      } else {
        gemv(l.wgu.rows(0, H), xb, gu, false);
        gemv(l.wgu.rows(H, H), xb, gu + H, false);
        act_mul_kernel<<<(H + 255) / 256, 256, 0, st>>>(gu, hb, H, 1, gemma);
      }
      if (gemma) {
        mm(l.wdown, hb, tmp, M, false);
        norm_add_kernel<<<M, 256, 0, st>>>(h, tmp, l.post_ffn_norm, D, c.eps);
      } else if (fused) {
        mm(l.wdown, hb, h, M, true);
      } else {
        gemv(l.wdown, hb, tmp, false);
        add_kernel<<<(D + 255) / 256, 256, 0, st>>>(h, tmp, D);
      }
    }
    if (!sample) return;
    // LM head on the last row only
    rmsnorm_kernel<<<1, 256, 0, st>>>(h + (size_t)(M - 1) * D, final_norm, xb, D, c.eps);
    gemv(emb, xb, logits, false);
    sample_kernel<<<1, 1024, 0, st>>>(logits, c.vocab, temp, seed, tokens, d_pos, M);
  }

  void set_prompt(const std::vector<int>& ids) {
    CK(cudaMemcpyAsync(tokens, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, st));
    int zero = 0;
    CK(cudaMemcpyAsync(d_pos, &zero, 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
  }
  // prefill: the whole prompt in slices of max_m tokens; returns the first generated token
  int prefill(const std::vector<int>& ids) {
    set_prompt(ids);
    int n = ids.size();
    for (int s = 0; s < n; s += max_m) {
      int m = std::min(max_m, n - s);
      bool last = s + m == n;
      forward(m, last);
      if (!last) {  // advance the position by hand when no sampler ran
        int p = s + m;
        CK(cudaMemcpyAsync(d_pos, &p, 4, cudaMemcpyHostToDevice, st));
      }
    }
    return read_last(n);
  }
  int read_last(int pos) {
    CK(cudaMemcpyAsync(h_tok, tokens + pos, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return *h_tok;
  }
  // one decode step (the token at *d_pos is already in place); returns the new token
  int decode_step(int pos) {
    if (variant >= V_GRAPH) {
      if (!gexec) {
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        forward(1);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&gexec, graph, 0));
      }
      CK(cudaGraphLaunch(gexec, st));
    } else {
      forward(1);
    }
    return read_last(pos + 1);
  }
};

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double wall() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

static std::vector<std::vector<int>> read_token_file(const std::string& path) {
  std::vector<std::vector<int>> out;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::vector<int> v;
    int t;
    while (ss >> t) v.push_back(t);
    if (!v.empty()) out.push_back(v);
  }
  return out;
}

static long max_rss_mb() {
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_maxrss / 1024;
}

int main(int argc, char** argv) {
  std::string weights, mode = "bench", tokfile, out, vname = "splitk";
  int ctx = 2048, gen = 128, reps = 3, plen = 128;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--weights") weights = nx();
    else if (a == "--mode") mode = nx();
    else if (a == "--tokens") tokfile = nx();
    else if (a == "--out") out = nx();
    else if (a == "--variant") vname = nx();
    else if (a == "--ctx") ctx = std::stoi(nx());
    else if (a == "--gen") gen = std::stoi(nx());
    else if (a == "--reps") reps = std::stoi(nx());
    else if (a == "--prompt-len") plen = std::stoi(nx());
    else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
  }
  int variant = -1;
  for (int v = 0; v <= V_DP4A; v++)
    if (vname == kVariantNames[v]) variant = v;
  if (variant < 0) { fprintf(stderr, "unknown variant\n"); return 1; }
  auto prompts = read_token_file(tokfile);
  Engine e;
  double t0 = now();
  e.load(weights.c_str(), ctx, 512);
  e.variant = variant;
  double load_s = now() - t0;
  const char* qn[] = {"fp16", "int8", "int4"};
  fprintf(stderr, "loaded %s: %s, %d layers, dim %d, %.0f MB of weights, %.1f s\n", weights.c_str(), qn[e.c.quant],
          e.c.n_layers, e.c.dim, e.weight_bytes / 1e6, load_s);

  if (mode == "bench") {
    // prompt: the first plen tokens of the first line
    std::vector<int> ids(prompts[0].begin(), prompts[0].begin() + std::min<size_t>(plen, prompts[0].size()));
    // warm-up (also builds the CUDA graph)
    e.prefill(std::vector<int>(ids.begin(), ids.begin() + std::min<size_t>(32, ids.size())));
    for (int i = 0; i < 8; i++) e.decode_step(32 + i);
    for (int r = 0; r < reps; r++) {
      double w0 = wall();
      double a = now();
      int tok = e.prefill(ids);
      double b = now();
      int pos = ids.size();
      std::vector<int> outt = {tok};
      for (int i = 1; i < gen; i++) outt.push_back(e.decode_step(pos++));
      double d = now();
      printf("RESULT {\"rep\": %d, \"variant\": \"%s\", \"quant\": \"%s\", \"prompt_tokens\": %zu, \"gen_tokens\": %d, "
             "\"ttft_ms\": %.2f, \"prefill_tok_s\": %.1f, \"decode_tok_s\": %.2f, \"decode_ms_per_tok\": %.3f, "
             "\"weight_mb\": %.1f, \"load_s\": %.2f, \"max_rss_mb\": %ld, \"first_tokens\": [%d, %d, %d, %d], "
             "\"t_start\": %.3f, \"t_end\": %.3f}\n",
             r, kVariantNames[variant], qn[e.c.quant], ids.size(), gen, (b - a) * 1e3, ids.size() / (b - a),
             (gen - 1) / (d - b), (d - b) * 1e3 / (gen - 1), e.weight_bytes / 1e6, load_s, max_rss_mb(), outt[0],
             outt[1], outt[2], outt[3], w0, wall());
      fflush(stdout);
    }
  } else if (mode == "generate") {
    for (size_t p = 0; p < prompts.size(); p++) {
      int tok = e.prefill(prompts[p]);
      int pos = prompts[p].size();
      printf("TOKENS %zu %d", p, tok);
      for (int i = 1; i < gen; i++) printf(" %d", e.decode_step(pos++));
      printf("\n");
      fflush(stdout);
    }
  } else if (mode == "logits") {
    // logits after the prompt and after each of the next gen-1 greedy tokens, written as float32 rows
    FILE* f = fopen(out.c_str(), "wb");
    std::vector<float> lg(e.c.vocab);
    int pos = prompts[0].size();
    e.prefill(prompts[0]);
    for (int i = 0; i < gen; i++) {
      CK(cudaMemcpy(lg.data(), e.logits, e.c.vocab * 4, cudaMemcpyDeviceToHost));
      fwrite(lg.data(), 4, e.c.vocab, f);
      if (i + 1 < gen) e.decode_step(pos++);
    }
    fclose(f);
    printf("LOGITS %d rows\n", gen);
  } else if (mode == "ppl") {
    // each line is one window; score the second half like llama-perplexity
    double nll_sum = 0;
    long count = 0;
    std::vector<float> nll(64);
    for (auto& ids : prompts) {
      int n = ids.size(), half = n / 2;
      e.set_prompt(ids);
      for (int s = 0; s < n; s += e.max_m) {
        int m = std::min(e.max_m, n - s);
        if (s > 0) CK(cudaMemcpyAsync(e.d_pos, &s, 4, cudaMemcpyHostToDevice, e.st));
        e.forward(m, false);
        // final norm for every row, logits in slices of 64 rows
        rmsnorm_kernel<<<m, 256, 0, e.st>>>(e.h, e.final_norm, e.xb, e.c.dim, e.c.eps);
        for (int r0 = 0; r0 < m; r0 += 64) {
          int rows = std::min(64, m - r0);
          std::vector<int> tg(rows);
          for (int r = 0; r < rows; r++) {
            int p = s + r0 + r;
            tg[r] = (p + 1 < n) ? ids[p + 1] : 0;
          }
          int first = std::max(half - (s + r0), 0);
          if (first >= rows) continue;
          CK(cudaMemcpyAsync(e.targets, tg.data(), rows * 4, cudaMemcpyHostToDevice, e.st));
          e.gemm(e.emb, e.xb + (size_t)r0 * e.c.dim, e.logits, rows, false);
          nll_kernel<<<rows, 1024, 0, e.st>>>(e.logits, e.c.vocab, e.targets, e.nll);
          CK(cudaMemcpyAsync(nll.data(), e.nll, rows * 4, cudaMemcpyDeviceToHost, e.st));
          CK(cudaStreamSynchronize(e.st));
          for (int r = first; r < rows; r++) {
            int p = s + r0 + r;
            if (p + 1 < n) { nll_sum += nll[r]; count++; }
          }
        }
      }
    }
    printf("RESULT {\"ppl\": %.4f, \"ppl_tokens\": %ld, \"quant\": \"%s\"}\n", exp(nll_sum / count), count, qn[e.c.quant]);
  }
  CK(cudaDeviceSynchronize());
  return 0;
}
