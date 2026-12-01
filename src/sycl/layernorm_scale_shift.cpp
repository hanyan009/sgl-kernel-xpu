// out = layer_norm(x)[* weight + bias] * (1 + scale) + shift
// The DiT AdaLN modulation without a residual: scale/shift are shared by every row or per batch element.
// Rows torch-xpu normalizes with its vectorized LayerNorm take the bit-exact kernel (LayerNormExactKernel); the
// rest take LayerNormScaleShiftKernel (fp32 statistics, one rounding at the store).

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <vector>

#include "SYCLHelpers.h"
#include "Utils.h"
#include "sgl_kernel_export.h"

namespace at::native::xpu {

namespace {

constexpr int kLnSubGroupSize = 16;
constexpr int kLnThreadsPerBlock = 256;
// Bounds the per-thread register row below.
constexpr int kLnMaxHidden = 8192;

// One work-group per row. The row stays in fp32 registers between the mean and the
// variance pass; the only narrowing is the final store of `out`.
template <typename T, typename P, int kVecSize>
class LayerNormScaleShiftKernel {
 public:
  using Vec = vec_t<T, kVecSize>;
  using PVec = vec_t<P, kVecSize>;

  static constexpr int kMaxVecsPerThread = kLnMaxHidden / (kLnThreadsPerBlock * kVecSize);

  LayerNormScaleShiftKernel(
      T* out,
      const T* x,
      const P* weight,
      const P* bias,
      const P* scale,
      const P* shift,
      uint32_t num_rows,
      uint32_t hidden,
      uint32_t rows_per_batch,
      int64_t scale_batch_stride,
      int64_t shift_batch_stride,
      float eps)
      : out_(out),
        x_(x),
        weight_(weight),
        bias_(bias),
        scale_(scale),
        shift_(shift),
        num_rows_(num_rows),
        hidden_(hidden),
        rows_per_batch_(rows_per_batch),
        scale_batch_stride_(scale_batch_stride),
        shift_batch_stride_(shift_batch_stride),
        eps_(eps) {}

  [[sycl::reqd_sub_group_size(kLnSubGroupSize)]] void operator()(::sycl::nd_item<1> item) const {
    const uint32_t row = static_cast<uint32_t>(item.get_group(0));
    if (row >= num_rows_) return;

    const uint32_t tid = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t num_vecs = hidden_ / kVecSize;
    const size_t row_base = static_cast<size_t>(row) * hidden_;
    const int64_t batch = row / rows_per_batch_;

    const T* x_row = x_ + row_base;
    T* out_row = out_ + row_base;
    const P* scale_row = scale_ + batch * scale_batch_stride_;
    const P* shift_row = shift_ == nullptr ? nullptr : shift_ + batch * shift_batch_stride_;

    float row_vals[kMaxVecsPerThread][kVecSize];
    float thread_sum = 0.0f;

#pragma unroll
    for (int j = 0; j < kMaxVecsPerThread; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * kLnThreadsPerBlock;
      if (i < num_vecs) {
        const Vec xv = *reinterpret_cast<const Vec*>(x_row + static_cast<size_t>(i) * kVecSize);
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          const float val = static_cast<float>(xv[v]);
          row_vals[j][v] = val;
          thread_sum += val;
        }
      }
    }

    const float mean =
        ::sycl::reduce_over_group(item.get_group(), thread_sum, ::sycl::plus<float>()) / static_cast<float>(hidden_);

    // Corrected two-pass variance: the centered values still carry the rounding error of `mean`
    // (large when the mean dwarfs the spread), and their sum measures it.
    float thread_dev = 0.0f;
    float thread_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxVecsPerThread; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * kLnThreadsPerBlock;
      if (i < num_vecs) {
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          const float centered = row_vals[j][v] - mean;
          row_vals[j][v] = centered;
          thread_dev += centered;
          thread_sq += centered * centered;
        }
      }
    }

    const float inv_hidden = 1.0f / static_cast<float>(hidden_);
    const float dev = ::sycl::reduce_over_group(item.get_group(), thread_dev, ::sycl::plus<float>()) * inv_hidden;
    const float sq = ::sycl::reduce_over_group(item.get_group(), thread_sq, ::sycl::plus<float>()) * inv_hidden;
    const float var = ::sycl::fmax(sq - dev * dev, 0.0f);
    const float inv_std = ::sycl::rsqrt(var + eps_);

#pragma unroll
    for (int j = 0; j < kMaxVecsPerThread; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * kLnThreadsPerBlock;
      if (i < num_vecs) {
        const size_t col = static_cast<size_t>(i) * kVecSize;
        PVec wv, bv, shv;
        if (weight_ != nullptr) wv = *reinterpret_cast<const PVec*>(weight_ + col);
        if (bias_ != nullptr) bv = *reinterpret_cast<const PVec*>(bias_ + col);
        const PVec scv = *reinterpret_cast<const PVec*>(scale_row + col);
        if (shift_row != nullptr) shv = *reinterpret_cast<const PVec*>(shift_row + col);

        Vec ov;
#pragma unroll
        for (int v = 0; v < kVecSize; ++v) {
          float normed = (row_vals[j][v] - dev) * inv_std;
          if (weight_ != nullptr) normed *= static_cast<float>(wv[v]);
          if (bias_ != nullptr) normed += static_cast<float>(bv[v]);
          const float sh = shift_row != nullptr ? static_cast<float>(shv[v]) : 0.0f;
          ov[v] = static_cast<T>(normed * (1.0f + static_cast<float>(scv[v])) + sh);
        }
        *reinterpret_cast<Vec*>(out_row + col) = ov;
      }
    }
  }

 private:
  T* out_;
  const T* x_;
  const P* weight_;
  const P* bias_;
  const P* scale_;
  const P* shift_;
  uint32_t num_rows_;
  uint32_t hidden_;
  uint32_t rows_per_batch_;
  int64_t scale_batch_stride_;
  int64_t shift_batch_stride_;
  float eps_;
};

// ---------------------------------------------------------------------------------------------
// Bit-exact path: reproduces the reduction order and the per-op rounding of the eager chain
//   F.layer_norm(x) * (1 + scale) + shift      (torch-xpu vectorized LayerNorm, then three elementwise ops)
// ---------------------------------------------------------------------------------------------
#pragma clang fp contract(off)

constexpr int kExactSubGroup = 32;
constexpr int kExactVec = 4;

struct Welford {
  float mean;
  float m2;
  float cnt;
};

// torch-xpu WelfordCombine(dataB = self, dataA = other).
inline Welford welford_combine(const Welford& b, const Welford& a) {
  const float delta = b.mean - a.mean;
  const float cnt = a.cnt + b.cnt;
  const float coef = ::sycl::native::recip(cnt);
  const float n_a = a.cnt * coef;
  const float n_b = b.cnt * coef;
  const float mean = ::sycl::fma(n_a, a.mean, n_b * b.mean);
  const float m2 = ::sycl::fma(delta * delta * a.cnt, n_b, a.m2 + b.m2);
  const bool pos = cnt > 0.0f;
  return {pos ? mean : 0.0f, pos ? m2 : 0.0f, cnt};
}

inline Welford welford_push(const Welford& w, float v) {
  const float cnt = w.cnt + 1.0f;
  const float rcp = ::sycl::native::recip(cnt);
  const float delta = v - w.mean;
  const float mean = ::sycl::fma(delta, rcp, w.mean);
  const float m2 = ::sycl::fma(delta, v - mean, w.m2);
  return {mean, m2, cnt};
}

// kIters: vectors per work-item (compile-time so the row stays in registers without dead iterations).
template <typename T, typename P, int kIters>
class LayerNormExactKernel {
 public:
  using Vec = vec_t<T, kExactVec>;
  using PVec = vec_t<P, kExactVec>;

  LayerNormExactKernel(
      T* out,
      const T* x,
      const P* weight,
      const P* bias,
      const P* scale,
      const P* shift,
      uint32_t hidden,
      uint32_t rows_per_batch,
      int64_t scale_batch_stride,
      int64_t shift_batch_stride,
      uint32_t work_group,
      float eps)
      : out_(out),
        x_(x),
        weight_(weight),
        bias_(bias),
        scale_(scale),
        shift_(shift),
        hidden_(hidden),
        rows_per_batch_(rows_per_batch),
        scale_batch_stride_(scale_batch_stride),
        shift_batch_stride_(shift_batch_stride),
        work_group_(work_group),
        eps_(eps) {}

  [[sycl::reqd_sub_group_size(kExactSubGroup)]] void operator()(::sycl::nd_item<1> item) const {
    auto sg = item.get_sub_group();
    const size_t row = item.get_group(0);
    const uint32_t tid = static_cast<uint32_t>(item.get_local_id(0));
    const uint32_t wg = work_group_;
    const uint32_t num_vecs = hidden_ / kExactVec;
    const T* x_row = x_ + row * hidden_;
    T* out_row = out_ + row * hidden_;
    const int64_t batch = static_cast<int64_t>(row / rows_per_batch_);
    const P* scale_row = scale_ + batch * scale_batch_stride_;
    const P* shift_row = shift_ == nullptr ? nullptr : shift_ + batch * shift_batch_stride_;

    auto slm = ::sycl::ext::oneapi::group_local_memory_for_overwrite<float[3 * kExactSubGroup + 2]>(item.get_group());
    float* slm_f = *slm;

    float vals[kIters][kExactVec];
    Welford w = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < kIters; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * wg;
      if (i < num_vecs) {
        const Vec xv = *reinterpret_cast<const Vec*>(x_row + static_cast<size_t>(i) * kExactVec);
#pragma unroll
        for (int v = 0; v < kExactVec; ++v) {
          vals[j][v] = static_cast<float>(xv[v]);
          w = welford_push(w, vals[j][v]);
        }
      }
    }

    // Lanes fold inside each sub-group (self = lower lane), then the sub-groups through SLM with the same pairing.
#pragma unroll
    for (int offset = kExactSubGroup / 2; offset >= 1; offset /= 2) {
      Welford other;
      other.mean = ::sycl::shift_group_left(sg, w.mean, offset);
      other.m2 = ::sycl::shift_group_left(sg, w.m2, offset);
      other.cnt = ::sycl::shift_group_left(sg, w.cnt, offset);
      w = welford_combine(w, other);
    }
    const uint32_t num_sg = wg / kExactSubGroup;
    const uint32_t sg_id = tid / kExactSubGroup;
    const uint32_t lane = tid % kExactSubGroup;
    if (num_sg > 1) {
      if (lane == 0) {
        slm_f[sg_id] = w.mean;
        slm_f[kExactSubGroup + sg_id] = w.m2;
        slm_f[2 * kExactSubGroup + sg_id] = w.cnt;
      }
      item.barrier(::sycl::access::fence_space::local_space);
      if (sg_id == 0) {
        if (lane < num_sg) {
          w = {slm_f[lane], slm_f[kExactSubGroup + lane], slm_f[2 * kExactSubGroup + lane]};
        }
        for (uint32_t offset = num_sg / 2; offset >= 1; offset /= 2) {
          Welford other;
          other.mean = ::sycl::shift_group_left(sg, w.mean, offset);
          other.m2 = ::sycl::shift_group_left(sg, w.m2, offset);
          other.cnt = ::sycl::shift_group_left(sg, w.cnt, offset);
          w = welford_combine(w, other);
        }
      }
    }
    if (tid == 0) {
      const float var = w.m2 / static_cast<float>(hidden_);
      slm_f[3 * kExactSubGroup] = w.mean;
      slm_f[3 * kExactSubGroup + 1] = ::sycl::rsqrt(var + eps_);
    }
    item.barrier(::sycl::access::fence_space::local_space);
    const float mean = slm_f[3 * kExactSubGroup];
    const float rstd = slm_f[3 * kExactSubGroup + 1];

#pragma unroll
    for (int j = 0; j < kIters; ++j) {
      const uint32_t i = tid + static_cast<uint32_t>(j) * wg;
      if (i < num_vecs) {
        const size_t col = static_cast<size_t>(i) * kExactVec;
        PVec wv, bv, shv;
        if (weight_ != nullptr) wv = *reinterpret_cast<const PVec*>(weight_ + col);
        if (bias_ != nullptr) bv = *reinterpret_cast<const PVec*>(bias_ + col);
        const PVec scv = *reinterpret_cast<const PVec*>(scale_row + col);
        if (shift_row != nullptr) shv = *reinterpret_cast<const PVec*>(shift_row + col);
        Vec ov;
#pragma unroll
        for (int v = 0; v < kExactVec; ++v) {
          float y = rstd * (vals[j][v] - mean);
          // torch-xpu: fma((x - mean) * rstd, weight, bias)
          if (weight_ != nullptr && bias_ != nullptr) {
            y = ::sycl::fma(y, static_cast<float>(wv[v]), static_cast<float>(bv[v]));
          } else if (weight_ != nullptr) {
            y = y * static_cast<float>(wv[v]);
          } else if (bias_ != nullptr) {
            y = y + static_cast<float>(bv[v]);
          }
          float cur = static_cast<float>(static_cast<T>(y));  // LayerNorm output, in the dtype of x
          float sc = static_cast<float>(scv[v]);
          float one_s = 1.0f + sc;
          if constexpr (std::is_same_v<P, T>) one_s = static_cast<float>(static_cast<T>(one_s));
          cur = cur * one_s;
          if constexpr (std::is_same_v<P, T>) cur = static_cast<float>(static_cast<T>(cur));
          if (shift_row != nullptr) cur = cur + static_cast<float>(shv[v]);
          ov[v] = static_cast<T>(cur);
        }
        *reinterpret_cast<Vec*>(out_row + col) = ov;
      }
    }
  }

 private:
  T* out_;
  const T* x_;
  const P* weight_;
  const P* bias_;
  const P* scale_;
  const P* shift_;
  uint32_t hidden_;
  uint32_t rows_per_batch_;
  int64_t scale_batch_stride_;
  int64_t shift_batch_stride_;
  uint32_t work_group_;
  float eps_;
};

#pragma clang fp contract(on)

inline bool is_aligned(const void* ptr, int64_t bytes) {
  return reinterpret_cast<uintptr_t>(ptr) % static_cast<uintptr_t>(bytes) == 0;
}

struct VectorOperand {
  const void* data;
  int64_t element_size;
};

// The widest vector width that divides hidden and every vectorized operand's alignment.
int32_t select_vec_size(int64_t hidden, const std::vector<VectorOperand>& operands) {
  int32_t vec_size = (hidden % 8 == 0) ? 8 : (hidden % 4 == 0) ? 4 : (hidden % 2 == 0) ? 2 : 1;
  while (vec_size > 1) {
    bool aligned = true;
    for (const auto& operand : operands) {
      if (reinterpret_cast<uintptr_t>(operand.data) % static_cast<uintptr_t>(vec_size * operand.element_size) != 0) {
        aligned = false;
        break;
      }
    }
    if (aligned) break;
    vec_size /= 2;
  }
  return vec_size;
}

struct LaunchArgs {
  void* out;
  const void* x;
  const void* weight;
  const void* bias;
  const void* scale;
  const void* shift;
  int64_t num_rows;
  int64_t hidden;
  int64_t rows_per_batch;
  int64_t scale_batch_stride;
  int64_t shift_batch_stride;
  int32_t vec_size;
  float eps;
};

template <typename T, typename P>
void launch(::sycl::queue& queue, const LaunchArgs& a) {
  SGL_DISPATCH_VEC_SIZE_SET(a.vec_size, (1, 2, 4, 8), [&] {
    sycl_kernel_submit(
        static_cast<size_t>(a.num_rows) * kLnThreadsPerBlock,
        kLnThreadsPerBlock,
        queue,
        LayerNormScaleShiftKernel<T, P, VEC_SIZE>(
            static_cast<T*>(a.out),
            static_cast<const T*>(a.x),
            static_cast<const P*>(a.weight),
            static_cast<const P*>(a.bias),
            static_cast<const P*>(a.scale),
            static_cast<const P*>(a.shift),
            static_cast<uint32_t>(a.num_rows),
            static_cast<uint32_t>(a.hidden),
            static_cast<uint32_t>(a.rows_per_batch),
            a.scale_batch_stride,
            a.shift_batch_stride,
            a.eps));
  });
}

template <typename T, typename P, int kIters>
void launch_exact_iters(::sycl::queue& queue, const LaunchArgs& a, int64_t work_group) {
  sycl_kernel_submit(
      static_cast<size_t>(a.num_rows) * work_group,
      work_group,
      queue,
      LayerNormExactKernel<T, P, kIters>(
          static_cast<T*>(a.out),
          static_cast<const T*>(a.x),
          static_cast<const P*>(a.weight),
          static_cast<const P*>(a.bias),
          static_cast<const P*>(a.scale),
          static_cast<const P*>(a.shift),
          static_cast<uint32_t>(a.hidden),
          static_cast<uint32_t>(a.rows_per_batch),
          a.scale_batch_stride,
          a.shift_batch_stride,
          static_cast<uint32_t>(work_group),
          a.eps));
}

template <typename T, typename P>
void launch_exact(::sycl::queue& queue, const LaunchArgs& a, int64_t work_group) {
  const int64_t iters = (a.hidden / kExactVec + work_group - 1) / work_group;
  if (iters <= 1) {
    launch_exact_iters<T, P, 1>(queue, a, work_group);
  } else if (iters <= 2) {
    launch_exact_iters<T, P, 2>(queue, a, work_group);
  } else if (iters <= 4) {
    launch_exact_iters<T, P, 4>(queue, a, work_group);
  } else {
    launch_exact_iters<T, P, 8>(queue, a, work_group);
  }
}

// Work-group size of torch-xpu's vectorized LayerNorm for this row width and row count; 0 = not reproduced.
// Measured on Arc Pro B70 (256 EUs) by comparing the mean and rstd of every row bit for bit with
// torch.native_layer_norm, for bf16, fp16 and fp32: one work-group per row, the largest power of two not above
// hidden / 4 (at most 1024), shrunk to 128 once the rows outnumber the EUs.
int64_t exact_work_group(int64_t hidden, int64_t rows, int64_t eu_count) {
  if (hidden % kExactVec != 0 || hidden < 256 || hidden > kLnMaxHidden) return 0;
  const int64_t vecs = hidden / kExactVec;
  if (vecs > 1024) return 1024;
  int64_t work_group = 64;
  while (work_group * 2 <= vecs)
    work_group *= 2;
  if (work_group > 128 && rows > eu_count) work_group = 128;
  return work_group;
}

// scale/shift: `hidden` elements shared by every row, or batch * hidden elements, one row per batch element.
int64_t modulation_batch_stride(const torch::Tensor& t, int64_t batch, int64_t hidden, const char* name) {
  TORCH_CHECK(
      t.numel() == hidden || t.numel() == batch * hidden,
      "layernorm_scale_shift: ",
      name,
      " must have hidden (",
      hidden,
      ") or batch * hidden (",
      batch * hidden,
      ") elements, got ",
      t.sizes());
  return t.numel() == hidden ? 0 : hidden;
}

}  // namespace

SGL_KERNEL_EXPORT torch::Tensor layernorm_scale_shift(
    const torch::Tensor& x,
    const torch::Tensor& scale,
    const std::optional<torch::Tensor>& shift,
    const std::optional<torch::Tensor>& weight,
    const std::optional<torch::Tensor>& bias,
    double eps) {
  CHECK_INPUT(3, x);
  CHECK_DTYPES(x, at::ScalarType::Float, at::ScalarType::Half, at::ScalarType::BFloat16);
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "layernorm_scale_shift: eps must be positive and finite, got ", eps);

  const int64_t batch = x.size(0);
  const int64_t seq_len = x.size(1);
  const int64_t hidden = x.size(2);
  TORCH_CHECK(
      hidden > 0 && hidden <= kLnMaxHidden,
      "layernorm_scale_shift: hidden must be in [1, ",
      kLnMaxHidden,
      "], got ",
      hidden);

  // Modulation and affine operands share one dtype: the dtype of x or float32.
  const at::ScalarType param_dtype = scale.scalar_type();
  CHECK_INPUT(scale);
  TORCH_CHECK(
      param_dtype == x.scalar_type() || param_dtype == at::kFloat,
      "layernorm_scale_shift: scale must have the dtype of x or float32, got ",
      param_dtype);
  const int64_t scale_stride = modulation_batch_stride(scale, batch, hidden, "scale");
  int64_t shift_stride = 0;
  if (shift.has_value()) {
    CHECK_INPUT(shift.value());
    CHECK_DTYPE(param_dtype, shift.value());
    shift_stride = modulation_batch_stride(shift.value(), batch, hidden, "shift");
  }
  for (const auto* affine : {&weight, &bias}) {
    if (affine->has_value()) {
      CHECK_INPUT(affine->value());
      CHECK_DTYPE(param_dtype, affine->value());
      TORCH_CHECK(
          affine->value().numel() == hidden,
          "layernorm_scale_shift: weight and bias must have hidden elements, got ",
          affine->value().sizes());
    }
  }
  const auto device = x.device();
  for (const torch::Tensor* t :
       {&scale, shift ? &*shift : nullptr, weight ? &*weight : nullptr, bias ? &*bias : nullptr}) {
    TORCH_CHECK(
        t == nullptr || t->device() == device, "layernorm_scale_shift: all operands must be on the device of x");
  }

  c10::DeviceGuard guard(device);
  torch::Tensor out = at::empty_like(x);
  if (x.numel() == 0) return out;

  const void* shift_ptr = shift ? shift->data_ptr() : nullptr;
  const void* weight_ptr = weight ? weight->data_ptr() : nullptr;
  const void* bias_ptr = bias ? bias->data_ptr() : nullptr;
  const int64_t act_size = x.element_size();
  const int64_t param_size = scale.element_size();
  std::vector<VectorOperand> vector_operands = {
      {out.data_ptr(), act_size}, {x.data_ptr(), act_size}, {scale.data_ptr(), param_size}};
  if (shift_ptr != nullptr) vector_operands.push_back({shift_ptr, param_size});
  if (weight_ptr != nullptr) vector_operands.push_back({weight_ptr, param_size});
  if (bias_ptr != nullptr) vector_operands.push_back({bias_ptr, param_size});

  const LaunchArgs args = {
      out.data_ptr(),
      x.data_ptr(),
      weight_ptr,
      bias_ptr,
      scale.data_ptr(),
      shift_ptr,
      batch * seq_len,
      hidden,
      seq_len,
      scale_stride,
      shift_stride,
      select_vec_size(hidden, vector_operands),
      static_cast<float>(eps)};

  auto& queue = at::xpu::getCurrentXPUStream().queue();
  const int64_t eu_count = at::xpu::getDeviceProperties(device.index())->gpu_eu_count;
  const int64_t work_group = exact_work_group(hidden, batch * seq_len, eu_count);
  // torch-xpu takes its vectorized LayerNorm only for aligned rows; anything else is not reproduced.
  const bool exact = work_group > 0 && is_aligned(x.data_ptr(), kExactVec * act_size) &&
                     is_aligned(scale.data_ptr(), kExactVec * param_size) &&
                     (shift_ptr == nullptr || is_aligned(shift_ptr, kExactVec * param_size)) &&
                     (weight_ptr == nullptr || is_aligned(weight_ptr, kExactVec * param_size)) &&
                     (bias_ptr == nullptr || is_aligned(bias_ptr, kExactVec * param_size));
  AT_DISPATCH_FLOATING_TYPES_V2(x.scalar_type(), "layernorm_scale_shift", [&] {
    using input_t = sycl_type_t<scalar_t>;
    AT_DISPATCH_WEIGHT_TYPES(scalar_t, param_dtype, "layernorm_scale_shift params", [&] {
      using param_t = sycl_type_t<weight_t>;
      if (exact) {
        launch_exact<input_t, param_t>(queue, args, work_group);
      } else {
        launch<input_t, param_t>(queue, args);
      }
    });
  });
  return out;
}

}  // namespace at::native::xpu
