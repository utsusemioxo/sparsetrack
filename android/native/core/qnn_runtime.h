#pragma once

#include <memory>
#include <string>
#include <vector>

namespace sparsetrack {

// Runtime 在同一个 HTP 设备上加载多个单图 context。模型持有共享引用，
// 因此即使调用方先释放 Runtime，也不会提前卸载正在使用的 QNN 库。
class Model;
class Runtime {
public:
    Runtime();
    std::unique_ptr<Model> load(const std::string& path) const;

private:
    friend class Model;
    struct State;
    std::shared_ptr<State> state_;
};

class Model {
public:
    ~Model();
    // 形状和顺序来自 bin 的元数据。返回的指针由 Model 持有，下一次
    // execute 会覆盖输出。单个实例的写入、执行和读取应在同一线程串行完成。
    struct Tensor {
        std::string name;
        std::vector<unsigned> shape;
        size_t elements;
        bool fp16;
        void* data;
    };
    const std::vector<Tensor>& inputs() const;
    const std::vector<Tensor>& outputs() const;
    void execute();

private:
    friend class Runtime;
    struct Impl;
    explicit Model(std::shared_ptr<Runtime::State> state, const std::string& path);
    std::unique_ptr<Impl> impl_;
};

}  // namespace sparsetrack
