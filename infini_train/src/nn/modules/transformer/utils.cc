#include "infini_train/include/nn/modules/transformer/utils.h"

#include <cmath>
#include <limits>
#include <memory>
#include <ostream>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"

namespace infini_train {
namespace {
bool CanFuseRotary(const std::shared_ptr<Tensor> &x,
                   const std::shared_ptr<Tensor> &freq) {
  return Dispatcher::Instance().HasKernel(
             {x->GetDevice().type(), "RotaryEmbeddingForward"}) &&
         freq->Dtype() == DataType::kFLOAT32 &&
         (x->Dtype() == DataType::kFLOAT32 ||
          (x->Dtype() == DataType::kBFLOAT16 &&
           x->GetDevice().type() == Device::DeviceType::kCUDA));
}
}  // namespace
std::shared_ptr<Tensor> PrecomputeFreqsCis(int64_t dim, int64_t end,
                                           float theta, bool use_scaled,
                                           Device device) {
  auto dtype = DataType::kFLOAT32;
  CHECK_GE(dim, 2) << "dim must be >= 2 for slicing";

  auto arange = nn::init::Arange(0, dim, dtype, device)->Slice(0, 0, dim, 2);
  auto freqs = 1.0f / nn::function::Pow(theta, arange / float(dim));
  // TODO(zbl): use_scaled
  // if (use_scaled) {
  //     freqs = ApplyScaling(freqs, 8192.0f);
  // }
  auto t = nn::init::Arange(0, end, dtype, device);
  // (end, dim / 2)
  auto freqs_outer = t->Outer(freqs);
  auto cos = nn::function::Cos(freqs_outer);
  auto sin = nn::function::Sin(freqs_outer);
  // NOTE(zbl): torch script uses cis expression, here use stack
  // (end, dim / 2, 2)
  auto freqs_cis =
      nn::function::Stack(std::vector<std::shared_ptr<Tensor>>{cos, sin}, -1)
          ->Contiguous();

  return freqs_cis;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbedding(const std::shared_ptr<Tensor> &xq,
                     const std::shared_ptr<Tensor> &xk,
                     const std::shared_ptr<Tensor> &freqs_cis,
                     bool rotary_interleaved) {
  if (CanFuseRotary(xq, freqs_cis) && CanFuseRotary(xk, freqs_cis)) {
    return {std::make_shared<autograd::RotaryEmbedding>(
                rotary_interleaved, false, DataType::kFLOAT32)
                ->Apply({xq, freqs_cis})[0],
            std::make_shared<autograd::RotaryEmbedding>(
                rotary_interleaved, false, DataType::kFLOAT32)
                ->Apply({xk, freqs_cis})[0]};
  }
  const auto &x_shape = xq->Dims();  // (B, T, H, D)
  const int64_t T = x_shape[1];
  const int64_t D = x_shape[3];

  std::vector<int64_t> target_shape = {1, T, 1, D / 2, 2};
  auto cos_sin = freqs_cis->View(target_shape);  // -> (1, T, 1, D/2, 2)

  auto cos = cos_sin->Slice(-1, 0, 1, 1)->Squeeze(-1);  // (1, T, 1, D/2)
  auto sin = cos_sin->Slice(-1, 1, 2, 1)->Squeeze(-1);  // (1, T, 1, D/2)

  auto slice_pair = [rotary_interleaved](const std::shared_ptr<Tensor> &x) {
    const auto dim = x->Dims().back();
    if (rotary_interleaved) {
      return std::make_pair(x->Slice(-1, 0, dim, 2), x->Slice(-1, 1, dim, 2));
    }
    return std::make_pair(x->Slice(-1, 0, dim / 2), x->Slice(-1, dim / 2, dim));
  };

  auto rotate = [&](const std::shared_ptr<Tensor> &x) {
    auto [left, right] = slice_pair(x);
    auto rotated_left = left * cos - right * sin;
    auto rotated_right = left * sin + right * cos;
    if (rotary_interleaved) {
      return nn::function::Stack(
                 std::vector<std::shared_ptr<Tensor>>{rotated_left,
                                                      rotated_right},
                 -1)
          ->Flatten(-2);
    }
    return nn::function::Concat(
        std::vector<std::shared_ptr<Tensor>>{rotated_left, rotated_right}, -1);
  };

  return {rotate(xq), rotate(xk)};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
ApplyRotaryEmbeddingForAttention(const std::shared_ptr<Tensor> &xq,
                                 const std::shared_ptr<Tensor> &xk,
                                 const std::shared_ptr<Tensor> &freqs_cis,
                                 bool rotary_interleaved) {
  const auto context = GetCurrentAutocastContext();
  auto dtype = DataType::kFLOAT32;
  if (context.enabled && context.device_type == xq->GetDevice().type() &&
      context.autocast_dtype == DataType::kBFLOAT16 &&
      xq->GetDevice().type() == Device::DeviceType::kCUDA)
    dtype = DataType::kBFLOAT16;
  if (CanFuseRotary(xq, freqs_cis) && CanFuseRotary(xk, freqs_cis)) {
    return {std::make_shared<autograd::RotaryEmbedding>(rotary_interleaved,
                                                        true, dtype)
                ->Apply({xq, freqs_cis})[0],
            std::make_shared<autograd::RotaryEmbedding>(rotary_interleaved,
                                                        true, dtype)
                ->Apply({xk, freqs_cis})[0]};
  }
  auto [q, k] = ApplyRotaryEmbedding(xq, xk, freqs_cis, rotary_interleaved);
  return {q->Transpose(1, 2), k->Transpose(1, 2)};
}

std::shared_ptr<Tensor> RepeatKVHeads(const std::shared_ptr<Tensor> &x,
                                      int64_t n_rep) {
  if (n_rep == 1) {
    return x;
  }

  const auto &shape = x->Dims();
  const int64_t B = shape[0], H = shape[1], T = shape[2], D = shape[3];
  return x->View({B, H, 1, T, D})
      ->RepeatInterleave(n_rep, 2)
      ->Contiguous()
      ->View({B, H * n_rep, T, D});
}

std::shared_ptr<Tensor> AttentionQueryKey(const std::shared_ptr<Tensor> &q,
                                          const std::shared_ptr<Tensor> &k) {
  CHECK_EQ(q->Dims().size(), 4);
  CHECK_EQ(k->Dims().size(), 4);
  const auto &qs = q->Dims();
  const auto &ks = k->Dims();
  CHECK_EQ(qs[0], ks[0]);
  CHECK_EQ(qs[3], ks[3]);
  CHECK_GT(ks[1], 0);
  CHECK_EQ(qs[1] % ks[1], 0);
  if (qs[1] == ks[1]) return q->Matmul(k->Transpose(-2, -1));
  // Adjacent query heads share one KV head. Folding them into GEMM's row
  // dimension also makes dK sum over the group without an expanded gradient.
  auto grouped = q->Reshape({qs[0], ks[1], (qs[1] / ks[1]) * qs[2], qs[3]});
  return grouped->Matmul(k->Transpose(-2, -1))
      ->View({qs[0], qs[1], qs[2], ks[2]});
}

std::shared_ptr<Tensor> AttentionProbabilityValue(
    const std::shared_ptr<Tensor> &probabilities,
    const std::shared_ptr<Tensor> &v) {
  CHECK_EQ(probabilities->Dims().size(), 4);
  CHECK_EQ(v->Dims().size(), 4);
  const auto &ps = probabilities->Dims();
  const auto &vs = v->Dims();
  CHECK_EQ(ps[0], vs[0]);
  CHECK_EQ(ps[3], vs[2]);
  CHECK_GT(vs[1], 0);
  CHECK_EQ(ps[1] % vs[1], 0);
  if (ps[1] == vs[1]) return probabilities->Matmul(v);
  auto grouped =
      probabilities->Reshape({ps[0], vs[1], (ps[1] / vs[1]) * ps[2], ps[3]});
  return grouped->Matmul(v)->View({ps[0], ps[1], ps[2], vs[3]});
}

std::shared_ptr<Tensor> ScaledDotProductAttention(
    const std::shared_ptr<Tensor> &q, const std::shared_ptr<Tensor> &k,
    const std::shared_ptr<Tensor> &v, int64_t num_gqa_groups,
    const std::shared_ptr<Tensor> &mask) {
  const int64_t num_q_heads = q->Dims()[1];
  CHECK_EQ(k->Dims()[1], num_gqa_groups);
  CHECK_EQ(v->Dims()[1], num_gqa_groups);
  CHECK_EQ(num_q_heads % num_gqa_groups, 0);
  const float scale = static_cast<float>(
      1.0 / std::sqrt(static_cast<double>(q->Dims().back())));
  auto scores = AttentionQueryKey(q, k) * scale;
  if (mask) {
    scores = scores->MaskedFill(mask, std::numeric_limits<float>::lowest());
  }
  auto probs = nn::function::Softmax(scores, -1);
  return AttentionProbabilityValue(probs, v);
}
}  // namespace infini_train
