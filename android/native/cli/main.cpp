#include "qnn_runtime.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

using sparsetrack::Model;
using std::string;

namespace {
// qnn-net-run 默认用 FP32 RAW 交换数据。只在测试入口转换，核心库
// 保留图的原生精度和布局，方便后续 Tracker 复用设备端缓冲区。
void readInput(const Model::Tensor& t, const string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (file.tellg() != static_cast<std::streamoff>(t.elements * sizeof(float)))
        throw std::runtime_error("Missing or wrong size: " + path);
    std::vector<float> data(t.elements);
    if (!file.seekg(0).read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float)))
        throw std::runtime_error("Read failed: " + path);
    if (t.fp16) std::copy(data.begin(), data.end(), static_cast<__fp16*>(t.data));
    else std::copy(data.begin(), data.end(), static_cast<float*>(t.data));
}

void writeOutput(const Model::Tensor& t, const string& path) {
    std::vector<float> data(t.elements);
    if (t.fp16) std::copy_n(static_cast<__fp16*>(t.data), t.elements, data.begin());
    else std::copy_n(static_cast<float*>(t.data), t.elements, data.begin());
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    file.close();
    if (!file) throw std::runtime_error("Write failed: " + path);
}

void describe(const Model::Tensor& t) {
    std::cout << "  " << t.name << (t.fp16 ? " fp16" : " fp32");
    for (auto d : t.shape) std::cout << " " << d;
    std::cout << "\n";
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("Usage: qnn_check model_dir ...");
    sparsetrack::Runtime runtime;
    std::vector<std::unique_ptr<Model>> models;
    // 先加载所有图，确保每次执行时其余 context 仍常驻同一进程。
    for (int i = 1; i < argc; ++i) {
        string dir = argv[i];
        std::cout << "HTP " << dir << std::endl;
        auto& m = models.emplace_back(runtime.load(dir + "/model.bin"));
        for (const auto& t : m->inputs()) describe(t);
        for (const auto& t : m->outputs()) describe(t);
    }
    for (int i = 1; i < argc; ++i) {
        auto& m = *models[i - 1];
        string dir = argv[i];
        std::ifstream cases(dir + "/cases.txt");
        string id;
        if (!(cases >> id)) throw std::runtime_error("No inputs for " + dir);
        do {
            string prefix = dir + "/" + id + "_";
            for (const auto& t : m.inputs()) readInput(t, prefix + t.name + ".raw");
            m.execute();
            for (const auto& t : m.outputs())
                writeOutput(t, "out/" + dir + "_" + id + "_" + t.name + ".raw");
        } while (cases >> id);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
