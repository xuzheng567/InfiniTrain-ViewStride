#include <barrier>
#include <sstream>
#include <string>
#include <thread>

#include "gtest/gtest.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/profiler.h"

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
}  // namespace infini_train
