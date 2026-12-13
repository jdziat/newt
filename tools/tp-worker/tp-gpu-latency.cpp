// Stage-1 microbenchmark for the GPU-resident all-reduce (task 12).
//
// Measures, with raw Vulkan, the round trip of
//   GPU publish (stage copy + flag store) -> CPU helper observes -> CPU writes result + flag -> GPU wait returns
// through host-visible coherent memory, with no network. Period between successive CPU observations of the publish
// flag is the full round trip (GPU wait return + next publish + CPU observe + CPU write).
//
// Safety: every GPU spin is bounded (shader cap), the CPU helper has a wall-clock deadline and always writes the
// result flag on exit, and the whole run uses < 1 MB of device memory.
//
// usage: tp-gpu-latency [--bytes N] [--iters N] [--mode loop|split] [--cap N] [--pin CPU] [--checkcpu]
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <smmintrin.h>
#include "tp-gpu-latency-spv.h"

#define VK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d (%s:%d)\n", #x, (int) r_, __FILE__, __LINE__); exit(2); } } while (0)

struct shared_hdr {
    volatile uint32_t pub_seq;  uint32_t pad0[15];
    volatile uint32_t res_seq;  uint32_t pad1[15];
    volatile uint32_t err;
    volatile uint32_t mismatches;
    volatile uint32_t waits;
    volatile uint32_t dbg_last, dbg_it; uint32_t pad2[11];
};
static_assert(sizeof(shared_hdr) == 192, "layout must match the shader");

struct pc_t { uint32_t phase, it0, K, n, cap; };

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    uint32_t bytes = 8192, iters = 20000, cap = 2000000;
    int pin = -1, force_mt = -1, pay_mt = -1;
    bool split = false; int cpumode = 2; // 0 sse loads+stores, 1 none, 2 stream loads, 3 read only
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bytes" && i + 1 < argc) bytes = atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
        else if (a == "--cap" && i + 1 < argc) cap = atoi(argv[++i]);
        else if (a == "--pin" && i + 1 < argc) pin = atoi(argv[++i]);
        else if (a == "--memtype" && i + 1 < argc) force_mt = atoi(argv[++i]);
        else if (a == "--paymem" && i + 1 < argc) pay_mt = atoi(argv[++i]);
        else if (a == "--cpumode" && i + 1 < argc) cpumode = atoi(argv[++i]);
        else if (a == "--mode" && i + 1 < argc) split = std::string(argv[++i]) == "split";
    }
    const uint32_t n = bytes / 4;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst; VK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t np = 0; vkEnumeratePhysicalDevices(inst, &np, nullptr);
    std::vector<VkPhysicalDevice> pds(np); vkEnumeratePhysicalDevices(inst, &np, pds.data());
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    for (auto d : pds) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || !pd) pd = d; }
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    printf("device: %s\n", props.deviceName);

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
    uint32_t qfi = 0; for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.vulkanMemoryModel = VK_TRUE; f12.vulkanMemoryModelDeviceScope = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext = &f12;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; VK(vkCreateDevice(pd, &dci, nullptr, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qfi, 0, &q);

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) printf("memtype %u flags 0x%x\n", i, mp.memoryTypes[i].propertyFlags);
    auto make = [&](VkDeviceSize sz, int forced, VkBuffer & buf, VkDeviceMemory & mem, void *& map) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK(vkCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
        // default: host-visible, coherent, and device-coherent+uncached (the only type where the GPU observes CPU stores)
        const VkMemoryPropertyFlags want = 0x1 << 1 | 0x1 << 2 | 0xc0;
        int mt = forced;
        for (uint32_t i = 0; mt < 0 && i < mp.memoryTypeCount; ++i)
            if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) mt = (int) i;
        if (mt < 0) { fprintf(stderr, "no suitable memory type\n"); exit(3); }
        printf("buffer of %llu B in memtype %d flags 0x%x\n", (unsigned long long) sz, mt, mp.memoryTypes[mt].propertyFlags);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
        VK(vkAllocateMemory(dev, &mai, nullptr, &mem));
        VK(vkBindBufferMemory(dev, buf, mem, 0));
        VK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &map));
        memset(map, 0, sz);
    };
    VkBuffer buf, pbuf; VkDeviceMemory mem, pmem; void * map; void * pmap;
    make(sizeof(shared_hdr), force_mt, buf, mem, map);
    make(2ull * bytes, pay_mt >= 0 ? pay_mt : force_mt, pbuf, pmem, pmap);
    auto * hdr = (shared_hdr *) map;
    float * stage  = (float *) pmap;
    float * result = stage + n;

    // pipeline
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = tp_gpu_latency_spv_len; smi.pCode = (const uint32_t *) tp_gpu_latency_spv;
    VkShaderModule sm; VK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}, {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dsli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsli.bindingCount = 2; dsli.pBindings = b;
    VkDescriptorSetLayout dsl; VK(vkCreateDescriptorSetLayout(dev, &dsli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_t)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; VK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    cpi.layout = pl;
    VkPipeline pipe; VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipe));
    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &dps;
    VkDescriptorPool dp; VK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dp; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds; VK(vkAllocateDescriptorSets(dev, &dsai, &ds));
    VkDescriptorBufferInfo dbi[2] = {{buf, 0, VK_WHOLE_SIZE}, {pbuf, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wds[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    for (int i = 0; i < 2; ++i) { wds[i].dstSet = ds; wds[i].dstBinding = i; wds[i].descriptorCount = 1; wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wds[i].pBufferInfo = &dbi[i]; }
    vkUpdateDescriptorSets(dev, 2, wds, 0, nullptr);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = qfi;
    VkCommandPool cp; VK(vkCreateCommandPool(dev, &cpci, nullptr, &cp));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cp; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb; VK(vkAllocateCommandBuffers(dev, &cbai, &cb));

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    const uint32_t first = 1;
    if (!split) {
        pc_t pc{2, first, iters, n, cap};
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(cb, 1, 1, 1);
    } else {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        for (uint32_t k = 0; k < iters; ++k) {
            for (uint32_t ph = 0; ph < 2; ++ph) {
                pc_t pc{ph, first + k, 1, n, cap};
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                vkCmdDispatch(cb, 1, 1, 1);
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
        }
    }
    VK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; VK(vkCreateFence(dev, &fci, nullptr, &fence));

    // CPU helper: spin on pub_seq, validate stage, write result, publish res_seq. Hard wall-clock deadline.
    std::vector<double> t_obs(iters + 2, 0.0);
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> cpu_bad{0}, cpu_seen{0};
    const double deadline_us = 60e6;
    std::thread helper([&] {
        if (pin >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(pin, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
        const double t0 = now_us();
        uint32_t want_seq = first;
        auto * pubp = (volatile uint32_t *) &hdr->pub_seq;
        auto * resp = (volatile uint32_t *) &hdr->res_seq;
        while (want_seq < first + iters && !stop.load(std::memory_order_relaxed)) {
            uint32_t v = __atomic_load_n(pubp, __ATOMIC_ACQUIRE);
            if (v == want_seq) {
                double t = now_us();
                t_obs[want_seq - first] = t;
                uint32_t bad = 0;
                if (cpumode != 1) for (uint32_t j = 0; j < n; j += 4) {
                    __m128 x = cpumode == 2 ? _mm_castsi128_ps(_mm_stream_load_si128((__m128i *) &stage[j])) : _mm_loadu_ps(&stage[j]);
                    float b0 = (float) (want_seq + j);
                    __m128 e = _mm_set_ps(b0 + 3.f, b0 + 2.f, b0 + 1.f, b0);
                    if (_mm_movemask_ps(_mm_cmpneq_ps(x, e))) bad++;
                    if (cpumode != 3) _mm_storeu_ps(&result[j], _mm_add_ps(x, x));
                }
                if (bad) cpu_bad.fetch_add(bad);
                __atomic_store_n(resp, want_seq, __ATOMIC_RELEASE);
                cpu_seen.store(want_seq);
                want_seq++;
            } else if (now_us() - t0 > deadline_us) { break; }
        }
    });

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    double ts = now_us();
    VK(vkQueueSubmit(q, 1, &si, fence));
    VkResult wr = vkWaitForFences(dev, 1, &fence, VK_TRUE, 90ull * 1000000000ull);
    double te = now_us();
    stop = true;
    helper.join();
    if (wr != VK_SUCCESS) { fprintf(stderr, "fence wait result %d (GPU still busy?)\n", (int) wr); return 4; }

    printf("mode=%s bytes=%u iters=%u wall=%.1f ms err=%u gpu_mismatch=%u cpu_bad=%u cpu_seen=%u\n",
           split ? "split" : "loop", bytes, iters, (te - ts) / 1e3, hdr->err, hdr->mismatches, cpu_bad.load(), cpu_seen.load());
    if (hdr->err) printf("GPU timeout: last res_seq seen %u while waiting for %u; cpu res_seq now %u pub_seq %u\n", hdr->dbg_last, hdr->dbg_it, hdr->res_seq, hdr->pub_seq);
    std::vector<double> d;
    for (uint32_t k = 1; k < cpu_seen.load() - first + 1 && k < iters; ++k) d.push_back(t_obs[k] - t_obs[k - 1]);
    if (d.size() > 100) d.erase(d.begin(), d.begin() + 50); // warmup
    if (d.empty()) { printf("no samples\n"); return 5; }
    std::sort(d.begin(), d.end());
    auto pct = [&](double p) { return d[std::min(d.size() - 1, (size_t) (p * d.size()))]; };
    double sum = 0; for (double x : d) sum += x;
    printf("round trip us: min %.1f  median %.1f  mean %.1f  p90 %.1f  p99 %.1f  p99.9 %.1f  max %.1f  (n=%zu, avg gpu spins/wait %.1f)\n",
           d[0], pct(0.5), sum / d.size(), pct(0.9), pct(0.99), pct(0.999), d.back(), d.size(), (double) hdr->waits / iters);
    int rc = (hdr->err || hdr->mismatches || cpu_bad) ? 1 : 0;
    printf("%s\n", rc ? "FAIL (stale/garbled data or timeout)" : "data check OK");

    vkDestroyFence(dev, fence, nullptr); vkDestroyCommandPool(dev, cp, nullptr);
    vkDestroyDescriptorPool(dev, dp, nullptr); vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr); vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr); vkUnmapMemory(dev, mem); vkDestroyBuffer(dev, buf, nullptr); vkUnmapMemory(dev, pmem); vkDestroyBuffer(dev, pbuf, nullptr); vkFreeMemory(dev, pmem, nullptr);
    vkFreeMemory(dev, mem, nullptr); vkDestroyDevice(dev, nullptr); vkDestroyInstance(inst, nullptr);
    return rc;
}
