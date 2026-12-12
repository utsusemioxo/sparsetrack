#include <onnxruntime_cxx_api.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>

using Tensor = std::vector<float>;
using State = std::vector<Tensor>;

Tensor read_tensor(std::string path, size_t count) {
    Tensor data(count);
    if (!std::ifstream(path, std::ios::binary).read(
            reinterpret_cast<char*>(data.data()), count * sizeof(float)))
        throw std::runtime_error(path);
    return data;
}

int main() {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "edge");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* init[] = {"pixels", "point"};
    const char* track[] = {"pixels", "s0", "s1", "s2", "s3", "s4", "s5"};
    const char* outputs[] = {"mask", "maskmem_features", "maskmem_pos_enc", "object_pointer"};
    Ort::Session session(nullptr);
    State history;
    for (int i = 0; i < 4; ++i) {
        auto id = std::to_string(i);
        if (i < 3)
            session = Ort::Session(env, ("step" + id + ".onnx").c_str(), opts);
        State data{read_tensor("frame" + id + ".raw", 3 * 1024 * 1024)};
        if (!i) data.push_back(read_tensor("point.raw", 2));
        data.insert(data.end(), history.begin(), history.end());
        std::vector<Ort::Value> inputs;
        for (size_t k = 0; k < data.size(); ++k) {
            auto shape = session.GetInputTypeInfo(k).GetTensorTypeAndShapeInfo().GetShape();
            inputs.push_back(Ort::Value::CreateTensor<float>(
                cpu, data[k].data(), data[k].size(), shape.data(), shape.size()));
        }
        auto out = session.Run(Ort::RunOptions{nullptr}, i ? track : init,
                               inputs.data(), inputs.size(), outputs, 4);
        if (i > 1) history.resize(3);
        for (int k = 1; k < 4; ++k) {
            auto p = out[k].GetTensorData<float>();
            history.emplace_back(p, p + out[k].GetTensorTypeAndShapeInfo().GetElementCount());
        }
        auto ref = read_tensor("ref" + id + ".raw", 256 * 256);
        auto mask = out[0].GetTensorData<float>();
        int common = 0, total = 0;
        for (size_t k = 0; k < ref.size(); ++k) {
            common += mask[k] > 0 && ref[k] > 0;
            total += mask[k] > 0 || ref[k] > 0;
        }
        std::cout << "Frame " << i << " IoU " << common << "/" << total << std::endl;
        if (!total || common < 0.99 * total) return 1;
    }
}
