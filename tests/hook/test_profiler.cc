#include <barrier>
#include <sstream>
#include <string>
#include <thread>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/profiler.h"

#include "tests/common/test_utils.h"

namespace infini_train {
TEST(ProfilerTest, ThreadTagsStayWithTheCallingThread) {
  auto &profiler = Profiler::Instance();
  profiler.Reset();
  std::barrier first(2);
  std::barrier second(2);
  std::thread a([&] {
    core::DeviceGuard guard{Device()};
    profiler.SetTag("thread_a_tag");
    profiler.StartRecord("thread_a_kernel", Device::DeviceType::kCPU);
    first.arrive_and_wait();
    second.arrive_and_wait();
    profiler.EndRecord("thread_a_kernel", Device::DeviceType::kCPU);
  });
  std::thread b([&] {
    core::DeviceGuard guard{Device()};
    first.arrive_and_wait();
    profiler.SetTag("thread_b_tag");
    profiler.StartRecord("thread_b_kernel", Device::DeviceType::kCPU);
    second.arrive_and_wait();
    profiler.EndRecord("thread_b_kernel", Device::DeviceType::kCPU);
  });
  a.join();
  b.join();
  std::ostringstream output;
  profiler.Report(output);
  EXPECT_NE(output.str().find("Tag: thread_a_tag"), std::string::npos);
  EXPECT_NE(output.str().find("Tag: thread_b_tag"), std::string::npos);
  profiler.Reset();
}
TEST(ProfilerTest, LogicalRanksOwnTheirCPURecords) {
  auto &profiler = Profiler::Instance();
  profiler.Reset();
  std::barrier first(2);
  std::barrier second(2);
  std::thread a([&] {
    core::DeviceGuard guard{Device()};
    profiler.SetRank(17);
    profiler.SetTag("worker_step");
    profiler.StartRecord("cpu_worker_a", Device::DeviceType::kCPU);
    first.arrive_and_wait();
    second.arrive_and_wait();
    profiler.EndRecord("cpu_worker_a", Device::DeviceType::kCPU);
  });
  std::thread b([&] {
    core::DeviceGuard guard{Device()};
    first.arrive_and_wait();
    profiler.SetRank(29);
    profiler.SetTag("worker_step");
    profiler.StartRecord("cpu_worker_b", Device::DeviceType::kCPU);
    second.arrive_and_wait();
    profiler.EndRecord("cpu_worker_b", Device::DeviceType::kCPU);
  });
  a.join();
  b.join();
  std::ostringstream output;
  profiler.Report(output);
  const auto report = output.str();
  const auto rank_a = report.find("=== Profiler Report for Rank 17 ===");
  const auto rank_b = report.find("=== Profiler Report for Rank 29 ===");
  ASSERT_NE(rank_a, std::string::npos);
  ASSERT_NE(rank_b, std::string::npos);
  EXPECT_LT(report.find("cpu_worker_a", rank_a), rank_b);
  EXPECT_NE(report.find("cpu_worker_b", rank_b), std::string::npos);
  profiler.Reset();
}
class ProfilerDeviceTest : public test::InfiniTrainTest {};

TEST_P(ProfilerDeviceTest, LogicalRankDoesNotChangeTheCUDADevice) {
  SKIP_CPU();
  core::DeviceGuard guard{GetDevice()};
  auto &profiler = Profiler::Instance();
  profiler.Reset();
  profiler.SetRank(17);
  profiler.SetTag("logical_worker");
  profiler.StartRecord("device_kernel", GetDevice().type());
  profiler.EndRecord("device_kernel", GetDevice().type());
  std::ostringstream report;
  profiler.Report(report);
  EXPECT_NE(report.str().find("=== Profiler Report for Rank 17 ==="),
            std::string::npos);
  std::ostringstream records;
  profiler.PrintRecords(records);
  EXPECT_NE(records.str().find(GetDevice().ToString()), std::string::npos);
  profiler.Reset();
}

INFINI_TRAIN_REGISTER_TEST(ProfilerDeviceTest);
}  // namespace infini_train
