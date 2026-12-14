#include "tracker.h"
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace sparsetrack;

template<class T> void load(const char* path, T& data) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (f.tellg() != sizeof(data) || !f.seekg(0).read(reinterpret_cast<char*>(data.data()), sizeof(data)))
        throw std::runtime_error(path);
}

int main() try {
    auto c = std::make_unique<Constants>();
    load("position", c->position);
    load("temporal", c->temporal);
    load("no_object", c->noObject);
    load("no_memory", c->noMemory);
    load("initial", c->initialPrompt);
    load("empty", c->emptyPrompt);
    auto tracker = std::make_unique<Tracker>(".", *c);
    std::ifstream frames("pixels.f16", std::ios::binary);
    std::ofstream csv("out/latency.csv"), masks("out/logits.f16", std::ios::binary);
    csv << "frame,image_ms,attention_ms,decoder_ms,writer_ms,process_ms\n";
    std::vector<Half> pixels(3*512*512);
    std::vector<Result> prefix;
    // 第二轮复用全部图和缓存，跨过第 36 帧以覆盖首轮空间记忆的淘汰。
    for (int pass = 0; pass < 2; ++pass) {
        tracker->reset();
        frames.seekg(0);
        for (int i = 0; i < (pass ? 37 : 300); ++i) {
            if (!frames.read(reinterpret_cast<char*>(pixels.data()), pixels.size()*sizeof(Half)))
                throw std::runtime_error("Missing frame " + std::to_string(i));
            auto start = std::chrono::steady_clock::now();
            auto r = tracker->process(pixels.data(), pixels.size());
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now()-start).count();
            if (pass) {
                if (std::memcmp(prefix[i].logits.data(), r.logits.data(), sizeof(r.logits)))
                    throw std::runtime_error("Reset mismatch " + std::to_string(i));
                continue;
            }
            if (i < 37) prefix.push_back(r);
            csv << i << ',' << r.imageMs << ',' << r.attentionMs << ',' << r.decoderMs
                << ',' << r.writerMs << ',' << ms << '\n';
            masks.write(reinterpret_cast<const char*>(r.logits.data()), sizeof(r.logits));
            if (i % 50 == 0) std::cout << "frame " << i << " " << ms << " ms" << std::endl;
        }
    }
    csv.close();
    masks.close();
    if (!csv || !masks) throw std::runtime_error("Cannot write results");
    std::cout << "PASS reset: 37 frames" << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
