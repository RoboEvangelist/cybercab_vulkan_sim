#include "perception/v15/LinearBoxDownsampler.hpp"
#include "core/Math.hpp"

#include <algorithm>

namespace cybercab::v15 {

int LinearBoxDownsampler::factorForWidth(int srcW) {
  if (srcW >= 2000) return 4;
  if (srcW > 724) return 2;
  return 1;
}

LinearBoxDownsampler::~LinearBoxDownsampler() { destroy(); }

void LinearBoxDownsampler::init(const VulkanContext& ctx,
                                const VulkanBuffer& srcLinear,
                                int srcW, int srcH, int numCams) {
  destroy();
  ctx_ = &ctx;
  pipe_.create(*ctx_, "shaders/v15_box_downsample.comp.spv",
               {
                 {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, 1},
                 {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, 1},
               },
               sizeof(DownsamplePC));
  set_ = pipe_.allocateDescriptorSet();
  rebind(srcLinear, srcW, srcH, numCams);
}

void LinearBoxDownsampler::rebind(const VulkanBuffer& srcLinear,
                                  int srcW, int srcH, int numCams) {
  if (!ctx_) return;
  srcW_ = std::max(1, srcW);
  srcH_ = std::max(1, srcH);
  numCams_ = std::max(1, numCams);
  factor_ = factorForWidth(srcW_);
  dstW_ = std::max(1, srcW_ / factor_);
  dstH_ = std::max(1, srcH_ / factor_);
  if (factor_ <= 1) {
    outSSBO_.destroy();
    return;
  }
  const VkDeviceSize outBytes =
    static_cast<VkDeviceSize>(numCams_) * dstW_ * dstH_ * sizeof(Vec4);
  outSSBO_.create(*ctx_, outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

  const VkDescriptorBufferInfo infos[2] = {
    srcLinear.descriptorInfo(),
    outSSBO_.descriptorInfo(),
  };
  VkWriteDescriptorSet writes[2]{};
  for (uint32_t b = 0u; b < 2u; ++b) {
    writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[b].dstSet = set_;
    writes[b].dstBinding = b;
    writes[b].descriptorCount = 1;
    writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[b].pBufferInfo = &infos[b];
  }
  vkUpdateDescriptorSets(ctx_->device(), 2, writes, 0, nullptr);
}

void LinearBoxDownsampler::destroy() {
  if (!ctx_) return;
  pipe_.destroy();
  outSSBO_.destroy();
  set_ = VK_NULL_HANDLE;
  srcW_ = 0;
  srcH_ = 0;
  dstW_ = 0;
  dstH_ = 0;
  numCams_ = 0;
  factor_ = 1;
  ctx_ = nullptr;
}

void LinearBoxDownsampler::recordDispatch(VkCommandBuffer cmd) const {
  if (!isActive()) return;
  const uint32_t gx = static_cast<uint32_t>((dstW_ + 15) / 16);
  const uint32_t gy = static_cast<uint32_t>((dstH_ + 15) / 16);
  const DownsamplePC pc{
    static_cast<uint32_t>(srcW_),
    static_cast<uint32_t>(srcH_),
    static_cast<uint32_t>(dstW_),
    static_cast<uint32_t>(dstH_),
    static_cast<uint32_t>(numCams_),
    static_cast<uint32_t>(factor_),
  };
  pipe_.bindAndDispatch(cmd, set_, gx, gy, static_cast<uint32_t>(numCams_),
                        &pc, sizeof(pc));
  cmdComputeBarrier(cmd);
}

}  // namespace cybercab::v15
