#include "tracker.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace sparsetrack {
namespace {
constexpr size_t embedding = 256 * 32 * 32;
Half* buffer(const std::vector<Model::Tensor>& tensors, const char* name, size_t n) {
    for (const auto& t : tensors)
        if (t.name == name && t.fp16 && t.elements == n) return static_cast<Half*>(t.data);
    throw std::runtime_error(std::string("Expected FP16 tensor: ") + name);
}

double run(Model& m) {
    auto start = std::chrono::steady_clock::now();
    m.execute();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// 对齐 HF interpolate(align_corners=false)，边缘复制。先插值 logits，
// 再对首帧做二值化、跟踪帧做 sigmoid，最后映射到 [-10, 10]。
void prepareMask(const Half* src, Half* dst, bool first) {
    for (int y = 0; y < 512; ++y) {
        float v = std::clamp((y + .5f) * .25f - .5f, 0.f, 127.f);
        int top = int(v);
        const Half* a = src + top * 128;
        const Half* b = src + std::min(top + 1, 127) * 128;
        for (int x = 0; x < 512; ++x) {
            float u = std::clamp((x + .5f) * .25f - .5f, 0.f, 127.f);
            int left = int(u), right = std::min(left + 1, 127);
            float f = u - left;
            float upper = (1-f) * a[left] + f * a[right];
            float lower = (1-f) * b[left] + f * b[right];
            float z = upper + (v-top) * (lower-upper);
            float prob = first ? float(z > 0) : 1.f / (1.f + std::exp(-z));
            dst[y * 512 + x] = prob * 20 - 10;
        }
    }
}
}

Tracker::Tracker(const std::string& dir, const Constants& c)
    : image_(runtime_.load(dir + "/image_encoder.bin")),
      attention_(runtime_.load(dir + "/memory_attention.bin")),
      decoder_(runtime_.load(dir + "/mask_decoder.bin")),
      writer_(runtime_.load(dir + "/memory_encoder.bin")),
      constants_(c), bank_(c.position.data(), c.temporal.data()) {}

Result Tracker::process(const Half* pixels, size_t elements) {
    if (!pixels || elements != 3 * 512 * 512) throw std::invalid_argument("Invalid RGB tensor");
    Result r;
    std::copy_n(pixels, elements, buffer(image_->inputs(), "pixels", elements));
    r.imageMs = run(*image_);
    auto& features = image_->outputs();
    auto vision = buffer(features, "image_embedding", embedding);
    auto& dec = decoder_->inputs();
    auto conditioned = buffer(dec, "conditioned", embedding);
    const bool first = frame_ == 0;
    if (first) {
        // 首帧没有历史。保持原始 vision 不变，后面的写入图仍需要它。
        for (size_t i = 0; i < embedding; ++i)
            conditioned[i] = vision[i] + constants_.noMemory[i / 1024];
    } else {
        auto& in = attention_->inputs();
        std::copy_n(vision, embedding, buffer(in, "vision", embedding));
        bank_.pack(buffer(in, "memory", 3648*64), buffer(in, "memory_pos", 3648*64),
                   buffer(in, "bias", 3648));
        r.attentionMs = run(*attention_);
        std::copy_n(buffer(attention_->outputs(), "conditioned", embedding), embedding, conditioned);
    }
    auto& prompt = first ? constants_.initialPrompt : constants_.emptyPrompt;
    std::copy_n(prompt.data(), 512, buffer(dec, "prompt", 512));
    std::copy_n(buffer(features, "high_res_0", 524288), 524288, buffer(dec, "high_res_0", 524288));
    std::copy_n(buffer(features, "high_res_1", 262144), 262144, buffer(dec, "high_res_1", 262144));
    r.decoderMs = run(*decoder_);
    auto& out = decoder_->outputs();
    auto scores = buffer(out, "scores", 3);
    int best = std::max_element(scores, scores + 3) - scores;
    const Half* pointer = constants_.noObject.data();
    if (*buffer(out, "presence", 1) > 0) {
        pointer = buffer(out, "pointers", 768) + best * 256;
        std::copy_n(buffer(out, "masks", 3*16384) + best*16384, 16384, r.logits.data());
    } else {
        std::fill_n(r.logits.data(), r.logits.size(), -1024);
    }

    // 所有图执行成功后再提交状态；当前帧只能读取之前帧的结果。
    Half* memory = nullptr;
    if (frame_ % 5 == 0) {
        auto& in = writer_->inputs();
        std::copy_n(vision, embedding, buffer(in, "vision", embedding));
        prepareMask(r.logits.data(), buffer(in, "mask_for_mem", 512*512), first);
        r.writerMs = run(*writer_);
        memory = buffer(writer_->outputs(), "memory_features", 512*64);
    }
    bank_.append(first, pointer, memory);
    ++frame_;
    return r;
}
}
