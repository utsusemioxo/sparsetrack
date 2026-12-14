#pragma once
#include "memory_bank.h"
#include "qnn_runtime.h"
#include <array>

namespace sparsetrack {
struct Constants {
    std::array<float, 512 * 64> position;
    std::array<float, 7 * 64> temporal;
    std::array<Half, 256> noObject;
    std::array<float, 256> noMemory;
    std::array<Half, 512> initialPrompt, emptyPrompt;
};

struct Result {
    std::array<Half, 128 * 128> logits;
    double imageMs = 0, attentionMs = 0, decoderMs = 0, writerMs = 0;
};

// 单目标同步跟踪器。输入是归一化后的 FP16 NCHW，返回值拥有自己的 mask。
class Tracker {
public:
    Tracker(const std::string& dir, const Constants& constants);
    Result process(const Half* pixels, size_t elements);
    void reset() { frame_ = 0; bank_.reset(); }
    // 同一视频重新点选时只替换首帧提示，不重复初始化四个 HTP 图。
    void restart(const std::array<Half, 512>& prompt) { reset(); constants_.initialPrompt = prompt; }

private:
    Runtime runtime_;
    std::unique_ptr<Model> image_, attention_, decoder_, writer_;
    Constants constants_;
    MemoryBank bank_;
    int frame_ = 0;
};
}
