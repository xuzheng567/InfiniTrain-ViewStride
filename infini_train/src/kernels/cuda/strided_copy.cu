#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/tensor_index.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {
// Remove singleton axes and merge adjacent contiguous chunks before device
// indexing. Offsets remain relative to DataPtr, including for sliced aliases.
common::TensorIndex CompactIndex(const Tensor &tensor) {
  auto index = common::MakeTensorIndex(tensor);
  int rank = 0;
  for (int dim = 0; dim < index.rank; ++dim) {
    if (index.sizes[dim] == 1) continue;
    if (rank > 0 &&
        index.strides[rank - 1] == index.sizes[dim] * index.strides[dim]) {
      index.sizes[rank - 1] *= index.sizes[dim];
      index.strides[rank - 1] = index.strides[dim];
    } else {
      index.sizes[rank] = index.sizes[dim];
      index.strides[rank++] = index.strides[dim];
    }
  }
  index.rank = rank;
  return index;
}
}  // namespace

template <typename T>
__global__ void StridedCopyKernel(const T *source, T *destination,
                                  common::TensorIndex src,
                                  common::TensorIndex dst, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<size_t>(blockDim.x) * gridDim.x) {
    destination[common::TensorIndexOffset(dst, i)] =
        source[common::TensorIndexOffset(src, i)];
  }
}

void StridedCopy(const std::shared_ptr<Tensor> &source,
                 const std::shared_ptr<Tensor> &destination) {
  const size_t count = source->NumElements();
  if (count == 0) return;
  destination->BumpVersion();
  const auto device = source->GetDevice();
  const auto stream =
      dynamic_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const unsigned blocks = static_cast<unsigned>(
      (count + 255) / 256 > 65535 ? 65535 : (count + 255) / 256);
  const auto src = CompactIndex(*source);
  const auto dst = CompactIndex(*destination);
  const auto copy = [&]<typename T>() {
    StridedCopyKernel<<<blocks, 256, 0, stream>>>(
        static_cast<const T *>(source->DataPtr()),
        static_cast<T *>(destination->DataPtr()), src, dst, count);
  };
  // Copy bits at the element width, avoiding separate byte transactions for
  // FP32/BF16 and preserving NaNs and integer representations exactly.
  switch (kDataTypeToSize.at(source->Dtype())) {
    case 1:
      copy.template operator()<uint8_t>();
      break;
    case 2:
      copy.template operator()<uint16_t>();
      break;
    case 4:
      copy.template operator()<uint32_t>();
      break;
    case 8:
      copy.template operator()<uint64_t>();
      break;
  }
}
}  // namespace infini_train::kernels::cuda

REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, StridedCopy,
                        infini_train::kernels::cuda::StridedCopy)
