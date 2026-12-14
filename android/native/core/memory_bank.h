#pragma once
#include <vector>

namespace sparsetrack {
using Half = __fp16;

// 固定 512 模型：第 0 槽永久保存首帧，其余槽循环复用。
// 写计数只包含非首帧；reset 后旧内容不可见，无需清空整个缓冲区。
class MemoryBank {
public:
    MemoryBank(const float* spatial, const float* temporal);
    void reset() { writes_ = pointers_ = 0; }
    void append(bool first, const Half* pointer, const Half* features);
    void pack(Half* memory, Half* pos, Half* bias) const;

private:
    int writes_ = 0, pointers_ = 0;
    std::vector<Half> spatial_, objects_, positions_;
};
}
