#pragma once
// FSD v15 Module 1b: box-filter downsampler for >724px cameras prior to M1c/M2a/M2b.
#include "core/VulkanBuffer.hpp"
#include "core/VulkanContext.hpp"
#include "core/VulkanPipeline.hpp"

#include <cstdint>

namespace cybercab::v15 {

class LinearBoxDownsampler {
public:
  LinearBoxDownsampler() = default;
  ~LinearBoxDownsampler();
  LinearBoxDownsampler(const LinearBoxDownsampler&) = delete;
  LinearBoxDownsampler& operator=(const LinearBoxDownsampler&) = delete;

  static int factorForWidth(int srcW);

  void init(const VulkanContext& ctx, const VulkanBuffer& srcLinear,
            int srcW, int srcH, int numCams);
  void rebind(const VulkanBuffer& srcLinear, int srcW, int srcH, int numCams);
  void destroy();

  void recordDispatch(VkCommandBuffer cmd) const;

  bool isActive() const { return factor_ > 1 && outSSBO_.handle() != VK_NULL_HANDLE; }
  const VulkanBuffer& outputSSBO() const { return outSSBO_; }
  int dstWidth() const { return dstW_; }
  int dstHeight() const { return dstH_; }
  int factor() const { return factor_; }

private:
  struct DownsamplePC {
    uint32_t srcW = 0u;
    uint32_t srcH = 0u;
    uint32_t dstW = 0u;
    uint32_t dstH = 0u;
    uint32_t numCams = 0u;
    uint32_t factor = 1u;
  };
  static_assert(sizeof(DownsamplePC) == 24, "DownsamplePC must match v15_box_downsample.comp");

  const VulkanContext* ctx_ = nullptr;
  int srcW_ = 0;
  int srcH_ = 0;
  int dstW_ = 0;
  int dstH_ = 0;
  int numCams_ = 0;
  int factor_ = 1;
  VulkanComputePipeline pipe_;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
  VulkanBuffer outSSBO_;
};

}  // namespace cybercab::v15
