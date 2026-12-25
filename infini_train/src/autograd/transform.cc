#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <limits>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
RotaryEmbedding::RotaryEmbedding(bool interleaved, bool head_major,
                                 DataType output_dtype)
    : Function(kType),
      interleaved_(interleaved),
      head_major_(head_major),
      output_dtype_(output_dtype) {}

std::vector<std::shared_ptr<Tensor>> RotaryEmbedding::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 2);
  const auto &x = inputs[0];
  const auto &frequencies = inputs[1];
  CHECK_EQ(x->Dims().size(), 4);
  CHECK_GT(x->Dims()[3], 0);
  CHECK_EQ(x->Dims()[3] % 2, 0);
  CHECK_EQ(frequencies->NumElements(), x->Dims()[1] * x->Dims()[3]);
  CHECK(x->GetDevice() == frequencies->GetDevice());
  CHECK(frequencies->Dtype() == DataType::kFLOAT32);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {x->GetDevice().type(), "RotaryEmbeddingForward"}, x, frequencies,
      interleaved_, head_major_, output_dtype_)};
}

void RotaryEmbedding::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward(inputs);
}

std::vector<std::shared_ptr<Tensor>> RotaryEmbedding::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto saved = ctx_.GetSavedTensors();
  const bool need_x = ctx_.needs_input_grad()[0];
  const bool need_freq = ctx_.needs_input_grad()[1];
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {saved[0]->GetDevice().type(), "RotaryEmbeddingBackward"}, saved[0],
      saved[1], grad_outputs.at(0), interleaved_, head_major_, need_x,
      need_freq);
}

std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {std::make_shared<Tensor>(*input,
                                   input->Layout().Transpose(dim0_, dim1_))};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  return {std::make_shared<Tensor>(
      *grad_output, grad_output->Layout().Transpose(dim0_, dim1_))};
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask_, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, mask_)};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveForward"}, input, repeat_, dim_)};
}

void RepeatInterleave::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "SplitForward"}, input, split_size_, dim_)};
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto device = grad_outputs[0]->GetDevice();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "SplitBackward"}, input_dims_, split_size_, dim_,
      grad_outputs)};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "StackForward"}, input_tensors, dim_)};
}

void Stack::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  const int64_t rank = grad_output->Dims().size();
  const int64_t dim = dim_ < 0 ? dim_ + rank : dim_;
  CHECK_GE(dim, 0);
  CHECK_LT(dim, rank);
  std::vector<std::shared_ptr<Tensor>> gradients;
  for (int64_t i = 0; i < grad_output->Dims()[dim]; ++i)
    gradients.push_back(grad_output->Narrow(dim, i, 1)->Squeeze(dim));
  return gradients;
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(input_tensors, dim_)};
}

void Concat::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  for (auto input : input_tensors) {
    input_dims_list_.push_back(input->Dims());
  }
}

std::vector<std::shared_ptr<Tensor>> Concat::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];
  const int64_t rank = grad_output->Dims().size();
  const int64_t dim = dim_ < 0 ? dim_ + rank : dim_;
  CHECK_GE(dim, 0);
  CHECK_LT(dim, rank);
  int64_t offset = 0;
  std::vector<std::shared_ptr<Tensor>> gradients;
  for (const auto &dims : input_dims_list_) {
    gradients.push_back(grad_output->Narrow(dim, offset, dims[dim]));
    offset += dims[dim];
  }
  return gradients;
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {std::make_shared<Tensor>(
      *input, input->Layout().Slice(starts_, ends_, steps_))};
}

void Slice::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = input_tensors[0]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs.at(0);
  const auto sliced = TensorLayout(input_dims_).Slice(starts_, ends_, steps_);
  CHECK(grad->Dims() == sliced.Sizes());
  if (sliced.Sizes() == input_dims_) return {grad->Detach()};

  auto &dispatcher = Dispatcher::Instance();
  const auto device = grad->GetDevice();
  if (grad->NumElements() != 0 && input_dims_.size() <= 8 &&
      (grad->Dtype() == DataType::kFLOAT32 ||
       grad->Dtype() == DataType::kBFLOAT16) &&
      !dispatcher.HasKernel({device.type(), "StridedCopy"}) &&
      dispatcher.HasKernel({device.type(), "SliceBackward"})) {
    core::DeviceGuard guard(device);
    std::vector<int64_t> starts, ends;
    bool safe_extents = true;
    for (size_t dim = 0; dim < input_dims_.size(); ++dim) {
      const auto size = input_dims_[dim];
      const auto normalize = [size](int64_t index) {
        if (index < 0) index += size;
        return std::clamp<int64_t>(index, 0, size);
      };
      starts.push_back(normalize(starts_[dim]));
      ends.push_back(normalize(ends_[dim]));
      // Legacy kernels use (length + step - 1) for ceiling division. Keep
      // unusually large valid steps on the checked-layout fallback path.
      safe_extents &= steps_[dim] <= std::numeric_limits<int64_t>::max() -
                                         (ends.back() - starts.back());
    }
    // Legacy SliceBackward reads only input shape/device. Reuse the gradient
    // storage for that metadata instead of retaining input activations or
    // allocating a second full-size buffer for an unused data argument.
    if (safe_extents) {
      auto shape = std::make_shared<Tensor>(
          *grad,
          TensorLayout(input_dims_, std::vector<int64_t>(input_dims_.size(), 0),
                       grad->StorageOffset()));
      return {dispatcher.Call<std::shared_ptr<Tensor>>(
          {device.type(), "SliceBackward"}, grad, shape, starts, ends, steps_)};
    }
  }
  auto result =
      std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
  result->Fill(0.0f);
  Tensor target(*result, result->Layout().Slice(starts_, ends_, steps_));
  target.CopyFrom(*grad);
  return {result};
}

}  // namespace infini_train::autograd
