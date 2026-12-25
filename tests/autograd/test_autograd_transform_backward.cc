#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradTransformBackwardTest, TransposeBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = transpose_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradTransformBackwardTest, SplitBackwardValues) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 5},
                                        DataType::kFLOAT32, GetDevice(), true);
  auto split = std::make_shared<autograd::Split>(2, 1);
  auto outputs = split->Apply({input});
  ASSERT_EQ(outputs.size(), 3);

  std::vector<std::shared_ptr<Tensor>> grad_outputs;
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto grad = std::make_shared<Tensor>(outputs[i]->Dims(), DataType::kFLOAT32,
                                         GetDevice());
    grad->Fill(static_cast<float>(i + 1));
    grad_outputs.push_back(grad);
  }

  auto grad_inputs = split->Backward(grad_outputs);
  ASSERT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0], {1.0f, 1.0f, 2.0f, 2.0f, 3.0f,
                                                1.0f, 1.0f, 2.0f, 2.0f, 3.0f});
}

TEST_P(AutogradTransformBackwardTest, StackBackwardValues) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto stack = std::make_shared<autograd::Stack>(1);
  auto outputs = stack->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(12);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  auto grad_inputs = stack->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  EXPECT_EQ(&grad_inputs[0]->Storage(), &grad_output->Storage());
  EXPECT_EQ(&grad_inputs[1]->Storage(), &grad_output->Storage());
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {0.0f, 1.0f, 2.0f, 6.0f, 7.0f, 8.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1],
                               {3.0f, 4.0f, 5.0f, 9.0f, 10.0f, 11.0f});
}

TEST_P(AutogradTransformBackwardTest, ConcatBackwardValues) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto concat = std::make_shared<autograd::Concat>(1);
  auto outputs = concat->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(6);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  auto grad_inputs = concat->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  EXPECT_EQ(&grad_inputs[0]->Storage(), &grad_output->Storage());
  EXPECT_EQ(&grad_inputs[1]->Storage(), &grad_output->Storage());
  test::ExpectTensorFloatEqual(grad_inputs[0], {0.0f, 1.0f, 3.0f, 4.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1], {2.0f, 5.0f});
}

TEST_P(AutogradTransformBackwardTest, PartitionGradientsKeepStridesAndOffsets) {
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 0.0f);
  auto storage =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4, 6},
                               DataType::kFLOAT32, GetDevice());
  auto seed = storage->Narrow(0, 1, 2)->Transpose(0, 1);
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{4, 2},
                                    DataType::kFLOAT32, GetDevice());
  a->Fill(0.0f);
  b->Fill(0.0f);
  auto concat = std::make_shared<autograd::Concat>(-2);
  concat->Apply({a, b});
  auto pieces = concat->Backward({seed});
  EXPECT_EQ(&pieces[1]->Storage(), &storage->Storage());
  EXPECT_EQ(pieces[1]->StorageOffset(), 8);
  EXPECT_EQ(pieces[1]->Strides(), seed->Strides());
  test::ExpectTensorFloatEqual(pieces[0], {6, 12, 7, 13});
  test::ExpectTensorFloatEqual(pieces[1], {8, 14, 9, 15, 10, 16, 11, 17});

  auto stacked_seed = seed->View({3, 2, 2});
  auto stack = std::make_shared<autograd::Stack>(-1);
  auto gradients = stack->Backward({stacked_seed});
  ASSERT_EQ(gradients.size(), 2);
  EXPECT_EQ(&gradients[0]->Storage(), &storage->Storage());
  EXPECT_EQ(gradients[1]->StorageOffset(), 12);
  test::ExpectTensorFloatEqual(gradients[0], {6, 7, 8, 9, 10, 11});
  test::ExpectTensorFloatEqual(gradients[1], {12, 13, 14, 15, 16, 17});
  test::ExpectTensorFloatEqual(seed,
                               {6, 12, 7, 13, 8, 14, 9, 15, 10, 16, 11, 17});
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformBackwardTest);
