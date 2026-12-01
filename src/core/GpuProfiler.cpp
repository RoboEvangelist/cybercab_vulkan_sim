#include "core/GpuProfiler.hpp"
#include "core/VulkanUtils.hpp"
#include <algorithm>
#include <cstring>

namespace cybercab {

GpuProfiler::~GpuProfiler() {
  destroy();
}

void GpuProfiler::init(const VulkanContext& ctx, uint32_t maxQueries) {
  destroy();
  ctx_ = &ctx;
  maxQueries_ = maxQueries;
  VkQueryPoolCreateInfo qpci{};
  qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpci.queryCount = maxQueries_;
  VK_CHECK(vkCreateQueryPool(ctx_->device(), &qpci, nullptr, &queryPool_));
  spans_.reserve(maxQueries_);
  rawScratch_.resize(maxQueries_, 0u);
}

void GpuProfiler::destroy() {
  if (ctx_ && ctx_->device() != VK_NULL_HANDLE && queryPool_ != VK_NULL_HANDLE) {
    vkDestroyQueryPool(ctx_->device(), queryPool_, nullptr);
    queryPool_ = VK_NULL_HANDLE;
  }
  ctx_ = nullptr;
  spans_.clear();
  rawScratch_.clear();
  nextQuery_ = 0;
}

void GpuProfiler::reset(VkCommandBuffer cmd) {
  if (queryPool_ == VK_NULL_HANDLE) return;
  vkCmdResetQueryPool(cmd, queryPool_, 0, maxQueries_);
  nextQuery_ = 0;
  spans_.clear();
}

void GpuProfiler::beginStage(VkCommandBuffer cmd, std::string_view name,
                             VkPipelineStageFlagBits stage) {
  if (queryPool_ == VK_NULL_HANDLE || nextQuery_ + 2 > maxQueries_) return;
  const uint32_t idx = nextQuery_++;
  vkCmdWriteTimestamp(cmd, stage, queryPool_, idx);
  StageSpan span{};
  span.nameLen = static_cast<uint8_t>(std::min<size_t>(name.size(), sizeof(span.name)));
  if (span.nameLen > 0u) {
    std::memcpy(span.name, name.data(), span.nameLen);
  }
  span.startIdx = idx;
  spans_.push_back(span);
}

void GpuProfiler::endStage(VkCommandBuffer cmd, std::string_view name,
                           VkPipelineStageFlagBits stage) {
  if (queryPool_ == VK_NULL_HANDLE || nextQuery_ >= maxQueries_) return;
  for (auto it = spans_.rbegin(); it != spans_.rend(); ++it) {
    if (!it->closed && std::string_view(it->name, it->nameLen) == name) {
      const uint32_t idx = nextQuery_++;
      vkCmdWriteTimestamp(cmd, stage, queryPool_, idx);
      it->endIdx = idx;
      it->closed = true;
      return;
    }
  }
}

std::map<std::string, double> GpuProfiler::resolveTimingsMs() {
  std::map<std::string, double> out;
  if (queryPool_ == VK_NULL_HANDLE || nextQuery_ == 0) {
    return out;
  }
  if (rawScratch_.size() < nextQuery_) {
    rawScratch_.resize(nextQuery_, 0u);
  }
  VkResult res = vkGetQueryPoolResults(
    ctx_->device(), queryPool_, 0, nextQuery_,
    static_cast<size_t>(nextQuery_) * sizeof(uint64_t), rawScratch_.data(),
    sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  if (res != VK_SUCCESS) {
    return out;
  }

  const double nsPerTick = static_cast<double>(ctx_->timestampPeriodNs());
  for (const auto& s : spans_) {
    if (s.closed && rawScratch_[s.endIdx] >= rawScratch_[s.startIdx]) {
      const double ms =
        static_cast<double>(rawScratch_[s.endIdx] - rawScratch_[s.startIdx]) *
        nsPerTick * 1e-6;
      out[std::string(s.name, s.nameLen)] += ms;
    }
  }
  return out;
}

} // namespace cybercab
