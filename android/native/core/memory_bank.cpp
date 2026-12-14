#include "memory_bank.h"
#include <algorithm>

namespace sparsetrack {
namespace {
constexpr int slot = 512 * 64;
constexpr int pointerSize = 256;
constexpr int pointerStart = 7 * 512;
constexpr int tokens = pointerStart + 16 * 4;
}

MemoryBank::MemoryBank(const float* spatial, const float* temporal)
    : spatial_(7 * slot), objects_(16 * pointerSize), positions_(7 * slot) {
    // 缓存七种相对时间的组合位置编码，避免每帧重新相加。
    for (int age = 0; age < 7; ++age)
        for (int i = 0; i < slot; ++i)
            positions_[age * slot + i] = spatial[i] + temporal[age * 64 + i % 64];
}

void MemoryBank::append(bool first, const Half* pointer, const Half* features) {
    int p = first ? 0 : 1 + pointers_++ % 15;
    std::copy_n(pointer, pointerSize, objects_.data() + p * pointerSize);
    if (features) {
        int m = first ? 0 : 1 + writes_++ % 6;
        std::copy_n(features, slot, spatial_.data() + m * slot);
    }
}

void MemoryBank::pack(Half* memory, Half* pos, Half* bias) const {
    std::fill_n(memory, tokens * 64, 0);
    std::fill_n(pos, tokens * 64, 0);
    std::fill_n(bias, tokens, -10000);
    // HF 空间特征按首帧、旧到新排列。首帧对应时间表最后一行，最近一次写入对应第 0 行。
    int count = std::min(writes_, 6);
    for (int i = 0; i <= count; ++i) {
        int age = i == 0 ? 6 : count - i;
        int src = i == 0 ? 0 : 1 + (writes_ - 1 - age) % 6;
        std::copy_n(spatial_.data() + src * slot, slot, memory + i * slot);
        std::copy_n(positions_.data() + age * slot, slot, pos + i * slot);
    }
    std::fill_n(bias, (count + 1) * 512, 0);

    // 指针区起点固定，与空间槽是否填满无关。按首帧、新到旧排列，每个占四个 token。
    int n = std::min(pointers_, 15);
    for (int i = 0; i <= n; ++i) {
        int src = i == 0 ? 0 : 1 + (pointers_ - i) % 15;
        std::copy_n(objects_.data() + src * pointerSize, pointerSize,
                    memory + pointerStart * 64 + i * pointerSize);
    }
    std::fill_n(bias + pointerStart, (n + 1) * 4, 0);
}
}
