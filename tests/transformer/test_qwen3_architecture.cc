#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/transformer_config.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;
namespace nn = infini_train::nn;

class Qwen3ArchitectureTest : public infini_train::test::InfiniTrainTest {};

namespace {
void CheckTinyTraining(Device device, int model_kind, DataType dtype) {
  nn::TransformerConfig config;
  config.block_size = 8;
  config.vocab_size = 32;
  config.original_vocab_size = 32;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = model_kind == 0 ? 4 : 2;
  config.n_embd = 16;
  config.ffn_hidden_size = 32;
  if (model_kind != 0) {
    config.position_embedding_type = nn::PositionEmbeddingType::kRoPE;
    config.activation_type = nn::MLPType::kSwiGLU;
    config.norm_type = nn::NormType::kRMSNorm;
    config.add_bias_linear = false;
    config.tie_weights = false;
    config.rotary_interleaved = model_kind == 1;
    config.qk_layernorm = model_kind == 2;
    config.use_scaled_rope = false;
  }
  if (model_kind == 3) {
    config.ffn_type = nn::FFNType::kMoE;
    nn::MoEConfig moe;
    moe.num_experts = 2;
    moe.router_topk = 2;
    moe.moe_ffn_hidden_size = 32;
    config.moe_config = moe;
  }
  auto model = std::make_shared<nn::TransformerModel>(config);
  const auto parameter_count = model->Parameters().size();
  for (const auto &[name, param] : model->NamedParameters()) {
    std::vector<float> values(param->NumElements());
    size_t seed = 0;
    for (unsigned char ch : name) seed += ch;
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = param->Dims().size() == 1
                      ? (name.ends_with("weight") ? 1.0f : 0.0f)
                      : 0.02f * std::sin(0.13f * ((i + seed) % 101));
    }
    param->CopyFrom(Tensor(values.data(), param->Dims(), DataType::kFLOAT32));
  }
  model->To(device);
  ASSERT_EQ(model->Parameters().size(), parameter_count);
  const int64_t tokens[] = {0, 1, 2, 3, 4, 5, 6, 7};
  const int64_t labels[] = {1, 2, 3, 4, 5, 6, 7, 8};
  Tensor cpu_input({2, 4}, DataType::kINT64);
  Tensor cpu_target({2, 4}, DataType::kINT64);
  for (size_t i = 0; i < 8; ++i) {
    static_cast<int64_t *>(cpu_input.DataPtr())[i] = tokens[i];
    static_cast<int64_t *>(cpu_target.DataPtr())[i] = labels[i];
  }
  auto input = std::make_shared<Tensor>(cpu_input.To(device));
  auto target = std::make_shared<Tensor>(cpu_target.To(device));
  auto params = model->Parameters();
  ASSERT_FALSE(params.empty());
  auto read = [device](const std::shared_ptr<Tensor> &tensor) {
    auto cpu = tensor->Contiguous()->To(Device());
    core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    return std::vector<float>(data, data + cpu.NumElements());
  };
  std::vector<std::vector<float>> before;
  for (const auto &param : params) before.push_back(read(param));
  optimizers::Adam optimizer(params, 1e-3f);
  nn::CrossEntropyLoss criterion;
  criterion.To(device);
  for (int step = 0; step < 2; ++step) {
    optimizer.ZeroGrad();
    AutocastGuard autocast(device.type(), dtype);
    auto logits = (*model)({input, target})[0];
    ASSERT_EQ(logits->Dims(), (std::vector<int64_t>{2, 4, 32}));
    auto loss = criterion({logits, target})[0];
    autocast.Disable();
    loss->Backward();
    const auto loss_values = read(loss);
    for (float value : loss_values) ASSERT_TRUE(std::isfinite(value));
    ::testing::Test::RecordProperty("loss_step_" + std::to_string(step),
                                    std::to_string(loss_values[0]));
    size_t gradients = 0;
    double gradient_squared_norm = 0;
    for (const auto &param : params) {
      if (!param->grad()) continue;
      ++gradients;
      for (float value : read(param->grad())) {
        ASSERT_TRUE(std::isfinite(value));
        gradient_squared_norm += static_cast<double>(value) * value;
      }
    }
    ASSERT_GT(gradients, 0);
    ::testing::Test::RecordProperty(
        "gradient_squared_norm_" + std::to_string(step),
        std::to_string(gradient_squared_norm));
    optimizer.Step();
  }
  bool changed = false;
  for (size_t i = 0; i < params.size(); ++i) {
    const auto values = read(params[i]);
    for (size_t j = 0; j < values.size(); ++j) {
      ASSERT_TRUE(std::isfinite(values[j]));
      changed |= values[j] != before[i][j];
    }
  }
  EXPECT_TRUE(changed);
}
}  // namespace

TEST_P(Qwen3ArchitectureTest, TinyGPT2TrainingFloat32) {
  CheckTinyTraining(GetDevice(), 0, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyLlamaTrainingFloat32) {
  CheckTinyTraining(GetDevice(), 1, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyQwenTrainingFloat32) {
  CheckTinyTraining(GetDevice(), 2, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyGPT2TrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 0, DataType::kBFLOAT16);
}
TEST_P(Qwen3ArchitectureTest, TinyLlamaTrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 1, DataType::kBFLOAT16);
}
TEST_P(Qwen3ArchitectureTest, TinyQwenTrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 2, DataType::kBFLOAT16);
}
TEST_P(Qwen3ArchitectureTest, TinyMixtralTrainingFloat32) {
  CheckTinyTraining(GetDevice(), 3, DataType::kFLOAT32);
}
TEST_P(Qwen3ArchitectureTest, TinyMixtralTrainingBfloat16) {
  SKIP_CPU();
  CheckTinyTraining(GetDevice(), 3, DataType::kBFLOAT16);
}

TEST_P(Qwen3ArchitectureTest, AttentionRegistersQKNormParameters) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.block_size = 16;
  config.vocab_size = 128;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 32;
  config.qk_layernorm = true;

  auto attention = std::make_shared<nn::CausalSelfAttention>(config);
  attention->To(GetDevice());
  auto state_dict = attention->StateDict();

  EXPECT_TRUE(state_dict.contains(
      std::string(nn::CausalSelfAttention::kQNormLayerName) + "." +
      nn::RMSNorm::kParamWeightName));
  EXPECT_TRUE(state_dict.contains(
      std::string(nn::CausalSelfAttention::kKNormLayerName) + "." +
      nn::RMSNorm::kParamWeightName));
  EXPECT_EQ(attention->Parameters().size(), 6);
}

TEST_P(Qwen3ArchitectureTest, QwenStyleModelForward) {
  SKIP_CPU();
  nn::TransformerConfig config;
  config.block_size = 16;
  config.vocab_size = 128;
  config.n_layer = 1;
  config.n_head = 4;
  config.n_kv_head = 2;
  config.n_embd = 32;
  config.qk_layernorm = true;

  auto model = std::make_shared<nn::TransformerModel>(config);
  model->To(GetDevice());
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                        DataType::kINT64, GetDevice());
  input->Fill(0);

  auto output = (*model)({input});
  ASSERT_EQ(output.size(), 1);
  EXPECT_EQ(output[0]->Dims(), (std::vector<int64_t>{2, 4, config.vocab_size}));
  output[0]->Sum(0)->Sum(0)->Sum(0)->Backward();
  for (const auto &parameter : model->Parameters()) {
    ASSERT_NE(parameter->grad(), nullptr);
    EXPECT_EQ(parameter->grad()->Dims(), parameter->Dims());
    auto gradient = parameter->grad()->To(Device(Device::DeviceType::kCPU, 0));
    const auto *data = static_cast<const float *>(gradient.DataPtr());
    for (int64_t i = 0; i < gradient.NumElements(); ++i) {
      EXPECT_TRUE(std::isfinite(data[i]));
    }
  }
}

TEST_P(Qwen3ArchitectureTest, RotaryEmbeddingSupportsInterleavedAndHalfSplit) {
  const float q_data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  const float k_data[] = {9.0f,  10.0f, 11.0f, 12.0f,
                          13.0f, 14.0f, 15.0f, 16.0f};
  const float freqs_data[] = {1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f};
  const std::vector<int64_t> shape = {1, 2, 1, 4};

  auto q =
      std::make_shared<Tensor>(q_data, shape, DataType::kFLOAT32, GetDevice());
  auto k =
      std::make_shared<Tensor>(k_data, shape, DataType::kFLOAT32, GetDevice());
  auto freqs =
      std::make_shared<Tensor>(freqs_data, std::vector<int64_t>{2, 2, 2},
                               DataType::kFLOAT32, GetDevice());

  auto [interleaved_q, interleaved_k] = ApplyRotaryEmbedding(q, k, freqs, true);
  test::ExpectTensorFloatEqual(
      interleaved_q, {1.0f, 2.0f, 3.0f, 4.0f, -6.0f, 5.0f, -8.0f, 7.0f});
  test::ExpectTensorFloatEqual(
      interleaved_k, {9.0f, 10.0f, 11.0f, 12.0f, -14.0f, 13.0f, -16.0f, 15.0f});

  auto [half_split_q, half_split_k] = ApplyRotaryEmbedding(q, k, freqs, false);
  test::ExpectTensorFloatEqual(
      half_split_q, {1.0f, 2.0f, 3.0f, 4.0f, -7.0f, -8.0f, 5.0f, 6.0f});
  test::ExpectTensorFloatEqual(
      half_split_k, {9.0f, 10.0f, 11.0f, 12.0f, -15.0f, -16.0f, 13.0f, 14.0f});
}

namespace {
void ExpectClose(const std::shared_ptr<Tensor> &actual,
                 const std::shared_ptr<Tensor> &expected, float tolerance) {
  ASSERT_EQ(actual->Dims(), expected->Dims());
  auto a_float = std::make_shared<Tensor>(actual->To(DataType::kFLOAT32));
  auto b_float = std::make_shared<Tensor>(expected->To(DataType::kFLOAT32));
  auto a = a_float->DenseCopy()->To(Device());
  auto b = b_float->DenseCopy()->To(Device());
  for (int64_t i = 0; i < a.NumElements(); ++i) {
    EXPECT_NEAR(static_cast<const float *>(a.DataPtr())[i],
                static_cast<const float *>(b.DataPtr())[i], tolerance)
        << i;
  }
}
std::shared_ptr<Tensor> Pattern(const std::vector<int64_t> &shape,
                                Device device, DataType dtype) {
  int64_t count = 1;
  for (auto size : shape) count *= size;
  std::vector<float> values(count);
  for (int64_t i = 0; i < count; ++i) values[i] = (i % 17 - 8) * 0.07f;
  auto input = std::make_shared<Tensor>(values.data(), shape,
                                        DataType::kFLOAT32, device);
  return std::make_shared<Tensor>(input->To(dtype))->RequiresGrad();
}
}  // namespace

TEST_P(Qwen3ArchitectureTest, FourDimensionalPackedQKNormMatchesFlattened) {
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (GetDevice().type() == Device::DeviceType::kCPU &&
        dtype == DataType::kBFLOAT16)
      continue;
    auto base = Pattern({2, 3, 6, 4}, GetDevice(), dtype);
    auto reference = Pattern({2, 3, 6, 4}, GetDevice(), dtype);
    nn::RMSNorm norm(4, 1e-5f, GetDevice());
    nn::RMSNorm old_norm(4, 1e-5f, GetDevice());
    auto view = base->Slice(2, 1, 5);
    auto old_view = reference->Slice(2, 1, 5);
    auto result = norm({view})[0];
    auto expected =
        old_norm({old_view->Reshape({24, 4})})[0]->View({2, 3, 4, 4});
    ExpectClose(result, expected, 2e-5f);
    auto seed = Pattern(result->Dims(), GetDevice(), DataType::kFLOAT32);
    (result * seed)->Flatten()->Sum(0)->Backward();
    (expected * seed)->Flatten()->Sum(0)->Backward();
    ExpectClose(base->grad(), reference->grad(), 3e-4f);
    ExpectClose(norm.parameter(nn::RMSNorm::kParamWeightName)->grad(),
                old_norm.parameter(nn::RMSNorm::kParamWeightName)->grad(),
                3e-4f);
  }
}

TEST_P(Qwen3ArchitectureTest, GroupedAttentionMatchesRepeatedKVGradients) {
  for (int64_t kv_heads : {1, 2, 4}) {
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      if (GetDevice().type() == Device::DeviceType::kCPU &&
          dtype == DataType::kBFLOAT16)
        continue;
      AutocastGuard autocast(GetDevice().type(), dtype);
      // Match mixed-precision training: FP32 leaves, BF16 GEMM compute.
      auto q = Pattern({2, 3, 4, 4}, GetDevice(), DataType::kFLOAT32);
      auto k = Pattern({2, 5, kv_heads, 4}, GetDevice(), DataType::kFLOAT32);
      auto v = Pattern({2, 5, kv_heads, 4}, GetDevice(), DataType::kFLOAT32);
      auto qr = Pattern(q->Dims(), GetDevice(), DataType::kFLOAT32);
      auto kr = Pattern(k->Dims(), GetDevice(), DataType::kFLOAT32);
      auto vr = Pattern(v->Dims(), GetDevice(), DataType::kFLOAT32);
      auto result =
          ScaledDotProductAttention(q->Transpose(1, 2), k->Transpose(1, 2),
                                    v->Transpose(1, 2), kv_heads, nullptr);
      auto scores = qr->Transpose(1, 2)->Matmul(
                        RepeatKVHeads(kr->Transpose(1, 2), 4 / kv_heads)
                            ->Transpose(-2, -1)) *
                    0.5f;
      auto expected =
          nn::function::Softmax(scores, -1)
              ->Matmul(RepeatKVHeads(vr->Transpose(1, 2), 4 / kv_heads));
      const float tolerance = dtype == DataType::kBFLOAT16 ? 0.006f : 3e-5f;
      ExpectClose(result, expected, tolerance);
      auto seed = Pattern(result->Dims(), GetDevice(), DataType::kFLOAT32);
      (result * seed)->Flatten()->Sum(0)->Backward();
      (expected * seed)->Flatten()->Sum(0)->Backward();
      ExpectClose(q->grad(), qr->grad(), tolerance);
      ExpectClose(k->grad(), kr->grad(), tolerance);
      ExpectClose(v->grad(), vr->grad(), tolerance);
    }
  }
}

TEST_P(Qwen3ArchitectureTest, StridedBackwardMatchesAnalyticalGradients) {
  auto base = Pattern({4, 6}, GetDevice(), DataType::kFLOAT32);
  auto bias = Pattern({8}, GetDevice(), DataType::kFLOAT32);
  auto x = base->Slice(1, 0, 6, 2)->Transpose(0, 1);
  auto b = bias->Slice(0, 1, 8, 2);
  auto seed = Pattern({4, 3}, GetDevice(), DataType::kFLOAT32);
  auto result = (nn::function::Sin(x) + x * b)->Transpose(0, 1);
  (result * seed)->Flatten()->Sum(0)->Backward();
  std::vector<float> dx(24, 0.0f), db(8, 0.0f);
  for (int64_t r = 0; r < 4; ++r) {
    const float bv = ((2 * r + 1) % 17 - 8) * 0.07f;
    for (int64_t c = 0; c < 3; ++c) {
      const float xv = ((r * 6 + 2 * c) % 17 - 8) * 0.07f;
      const float g = ((r * 3 + c) % 17 - 8) * 0.07f;
      dx[r * 6 + 2 * c] = (std::cos(xv) + bv) * g;
      db[2 * r + 1] += xv * g;
    }
  }
  ExpectClose(base->grad(),
              std::make_shared<Tensor>(dx.data(), base->Dims(),
                                       DataType::kFLOAT32, GetDevice()),
              2e-5f);
  ExpectClose(bias->grad(),
              std::make_shared<Tensor>(db.data(), bias->Dims(),
                                       DataType::kFLOAT32, GetDevice()),
              2e-5f);
}

namespace {
std::shared_ptr<Tensor> RotaryComposition(const std::shared_ptr<Tensor> &x,
                                          const std::shared_ptr<Tensor> &freq,
                                          bool interleaved) {
  const auto &s = x->Dims();
  auto cs = freq->View({1, s[1], 1, s[3] / 2, 2});
  auto c = cs->Slice(-1, 0, 1)->Squeeze(-1);
  auto n = cs->Slice(-1, 1, 2)->Squeeze(-1);
  auto l = interleaved ? x->Slice(-1, 0, s[3], 2) : x->Slice(-1, 0, s[3] / 2);
  auto r =
      interleaved ? x->Slice(-1, 1, s[3], 2) : x->Slice(-1, s[3] / 2, s[3]);
  auto a = l * c - r * n;
  auto b = l * n + r * c;
  return interleaved ? nn::function::Stack({a, b}, -1)->Flatten(-2)
                     : nn::function::Concat({a, b}, -1);
}
}  // namespace

TEST_P(Qwen3ArchitectureTest, FusedRotaryMatchesCompositionAndGradients) {
  for (bool interleaved : {false, true}) {
    for (bool head_major : {false, true}) {
      for (auto compute : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        if (GetDevice().type() == Device::DeviceType::kCPU &&
            compute == DataType::kBFLOAT16)
          continue;
        AutocastGuard autocast(GetDevice().type(), compute);
        auto base = Pattern({2, 3, 6, 6}, GetDevice(), DataType::kFLOAT32);
        auto ref_base = Pattern(base->Dims(), GetDevice(), DataType::kFLOAT32);
        auto freq_base = Pattern({3, 3, 4}, GetDevice(), DataType::kFLOAT32);
        auto ref_freq_base =
            Pattern(freq_base->Dims(), GetDevice(), DataType::kFLOAT32);
        auto x = base->Slice(2, 1, 5), xr = ref_base->Slice(2, 1, 5);
        auto f = freq_base->Slice(-1, 1, 4, 2),
             fr = ref_freq_base->Slice(-1, 1, 4, 2);
        auto actual = std::get<0>(
            head_major ? ApplyRotaryEmbeddingForAttention(x, x, f, interleaved)
                       : ApplyRotaryEmbedding(x, x, f, interleaved));
        const bool fused = Dispatcher::Instance().HasKernel(
            {GetDevice().type(), "RotaryEmbeddingForward"});
        const auto expected_dtype =
            fused && head_major && compute == DataType::kBFLOAT16 &&
                    GetDevice().type() == Device::DeviceType::kCUDA
                ? DataType::kBFLOAT16
                : DataType::kFLOAT32;
        EXPECT_EQ(actual->Dtype(), expected_dtype);
        auto expected = RotaryComposition(xr, fr, interleaved);
        if (head_major) expected = expected->Transpose(1, 2);
        auto rounded = std::make_shared<Tensor>(expected->To(actual->Dtype()));
        ExpectClose(actual, rounded, 2e-5f);
        if (fused) EXPECT_TRUE(actual->IsContiguous());
        if (fused && head_major) {
          auto grouped = actual->View({2, 2, 6, 6});
          EXPECT_EQ(grouped->DataPtr(), actual->DataPtr());
        }
        auto seed = Pattern(actual->Dims(), GetDevice(), DataType::kFLOAT32);
        (actual * seed)->Flatten()->Sum(0)->Backward();
        (expected * seed)->Flatten()->Sum(0)->Backward();
        ExpectClose(base->grad(), ref_base->grad(), 3e-5f);
        ExpectClose(freq_base->grad(), ref_freq_base->grad(), 3e-5f);
      }
    }
  }
}

TEST_P(Qwen3ArchitectureTest, FusedRotaryPackedBF16AndStridedGradient) {
  SKIP_CPU();
  if (!Dispatcher::Instance().HasKernel(
          {GetDevice().type(), "RotaryEmbeddingForward"}) ||
      !Dispatcher::Instance().HasKernel(
          {GetDevice().type(), "RotaryEmbeddingBackward"})) {
    GTEST_SKIP() << "backend has no native rotary kernels";
  }
  for (bool interleaved : {false, true}) {
    auto storage = Pattern({2, 3, 4, 12}, GetDevice(), DataType::kBFLOAT16);
    auto x = storage->Slice(-1, 1, 12, 2);
    auto freq =
        Pattern({3, 3, 4}, GetDevice(), DataType::kFLOAT32)->Slice(-1, 1, 4, 2);
    auto reference_x =
        std::make_shared<Tensor>(x->To(DataType::kFLOAT32))->RequiresGrad();
    auto reference_freq = freq->DenseCopy()->RequiresGrad();
    auto actual = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "RotaryEmbeddingForward"}, x, freq, interleaved,
        true, DataType::kBFLOAT16);
    auto expected = RotaryComposition(reference_x, reference_freq, interleaved)
                        ->Transpose(1, 2);
    ExpectClose(actual,
                std::make_shared<Tensor>(expected->To(DataType::kBFLOAT16)),
                2e-5f);
    auto seed = Pattern({2, 4, 6, 3}, GetDevice(), DataType::kFLOAT32)
                    ->Transpose(-2, -1);
    auto grads =
        Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
            {GetDevice().type(), "RotaryEmbeddingBackward"}, x, freq, seed,
            interleaved, true, true, true);
    (expected * seed)->Flatten()->Sum(0)->Backward();
    ExpectClose(grads[0], reference_x->grad(), 3e-5f);
    ExpectClose(grads[1], reference_freq->grad(), 3e-5f);
  }
  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{0, 3, 4, 6},
                                        DataType::kBFLOAT16, GetDevice());
  auto freq = Pattern({3, 3, 2}, GetDevice(), DataType::kFLOAT32);
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{0, 4, 3, 6},
                                       DataType::kFLOAT32, GetDevice());
  auto result =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {GetDevice().type(), "RotaryEmbeddingBackward"}, empty, freq, grad,
          false, true, true, true);
  EXPECT_EQ(result[0]->NumElements(), 0);
  test::ExpectTensorFloatEqual(result[1], 0.0f);
}

INFINI_TRAIN_REGISTER_TEST(Qwen3ArchitectureTest);
