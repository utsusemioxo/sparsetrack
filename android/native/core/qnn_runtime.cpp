#include "qnn_runtime.h"

#include <QnnInterface.h>
#include <System/QnnSystemInterface.h>
#include <dlfcn.h>

#include <fstream>
#include <stdexcept>

namespace sparsetrack {
namespace {
using std::runtime_error;
void check(Qnn_ErrorHandle_t status, const std::string& operation) {
    if (status != QNN_SUCCESS)
        throw runtime_error(operation + " failed: " + std::to_string(status));
}

// 只加载 HTP 后端。缺少库、版本不兼容或设备初始化失败时直接报错。
struct Library {
    void* handle;
    explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw runtime_error(dlerror());
    }
    ~Library() { dlclose(handle); }
    template<class Provider>
    const Provider& provider(const char* symbol) const {
        using Getter = Qnn_ErrorHandle_t (*)(const Provider***, uint32_t*);
        auto get = reinterpret_cast<Getter>(dlsym(handle, symbol));
        if (!get) throw runtime_error(dlerror());
        const Provider** list = nullptr;
        uint32_t count = 0;
        check(get(&list, &count), symbol);
        if (!count) throw runtime_error("No provider for " + std::string(symbol));
        return *list[0];
    }
};

void compatible(Qnn_Version_t version, unsigned major, unsigned minor) {
    if (version.major != major || version.minor < minor)
        throw runtime_error("Incompatible QAIRT headers and runtime");
}

// graphExecute 需要连续的 Qnn_Tensor_t 数组。另行持有数据缓冲区，
// 重复执行时只更新内容，避免每一帧重新分配内存。
struct Buffers {
    std::vector<Qnn_Tensor_t> descriptors;
    std::vector<std::unique_ptr<unsigned char[]>> storage;
    std::vector<Model::Tensor> views;

    template<class T> void bind(T& t) {
        bool half = t.dataType == QNN_DATATYPE_FLOAT_16;
        if (!half && t.dataType != QNN_DATATYPE_FLOAT_32)
            throw runtime_error("Expected FP16/FP32: " + std::string(t.name));
        size_t elements = 1;
        unsigned width = half ? 2 : 4;
        for (unsigned i = 0; i < t.rank; ++i) {
            unsigned d = t.dimensions[i];
            if (!d || elements > UINT32_MAX / width / d)
                throw runtime_error("Invalid tensor size: " + std::string(t.name));
            elements *= d;
        }
        auto bytes = static_cast<uint32_t>(elements * width);
        auto& data = storage.emplace_back(std::make_unique<unsigned char[]>(bytes));
        t.memType = QNN_TENSORMEMTYPE_RAW;
        t.clientBuf = {data.get(), bytes};
        views.push_back({t.name, {t.dimensions, t.dimensions + t.rank}, elements, half, data.get()});
    }

    void init(const Qnn_Tensor_t* tensors, unsigned count) {
        descriptors.assign(tensors, tensors + count);
        for (auto& t : descriptors) {
            if (t.version == QNN_TENSOR_VERSION_1) bind(t.v1);
            else if (t.version == QNN_TENSOR_VERSION_2) bind(t.v2);
            else throw runtime_error("Unsupported tensor version");
        }
    }
};
}  // namespace

struct Runtime::State {
    Library system{"libQnnSystem.so"}, htp{"libQnnHtp.so"};
    QNN_INTERFACE_VER_TYPE api{};
    QNN_SYSTEM_INTERFACE_VER_TYPE sys{};
    Qnn_BackendHandle_t backend{};
    Qnn_DeviceHandle_t device{};

    void init() {
        const auto& s = system.provider<QnnSystemInterface_t>("QnnSystemInterface_getProviders");
        const auto& h = htp.provider<QnnInterface_t>("QnnInterface_getProviders");
        compatible(s.systemApiVersion, QNN_SYSTEM_API_VERSION_MAJOR, QNN_SYSTEM_API_VERSION_MINOR);
        compatible(h.apiVersion.coreApiVersion, QNN_API_VERSION_MAJOR, QNN_API_VERSION_MINOR);
        sys = s.QNN_SYSTEM_INTERFACE_VER_NAME;
        api = h.QNN_INTERFACE_VER_NAME;
        check(api.backendCreate(nullptr, nullptr, &backend), "backendCreate");
        check(api.deviceCreate(nullptr, nullptr, &device), "deviceCreate");
    }
    ~State() {
        if (device) api.deviceFree(device);
        if (backend) api.backendFree(backend);
    }
};

struct Model::Impl {
    std::shared_ptr<Runtime::State> state;
    QnnSystemContext_Handle_t metadata{};
    Qnn_ContextHandle_t context{};
    Qnn_GraphHandle_t graph{};
    Buffers in, out;
    std::string name;

    // 描述符中的维度和名称仍指向 System Context 拥有的内存，
    // 必须等到图执行完毕并释放 HTP Context 后才能销毁它。
    ~Impl() {
        if (context) state->api.contextFree(context, nullptr);
        if (metadata) state->sys.systemContextFree(metadata);
    }

    template<class G> void configure(const G& g) {
        name = g.graphName;
        in.init(g.graphInputs, g.numGraphInputs);
        out.init(g.graphOutputs, g.numGraphOutputs);
    }
    template<class B> void inspect(const B& binary) {
        if (binary.numGraphs != 1) throw runtime_error("Expected one graph per context");
        const auto& g = binary.graphs[0];
        switch (g.version) {
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1: return configure(g.graphInfoV1);
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2: return configure(g.graphInfoV2);
            case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3: return configure(g.graphInfoV3);
            default: throw runtime_error("Unsupported graph version");
        }
    }

    void load(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto size = file.tellg();
        if (size <= 0) throw runtime_error("Missing or empty binary: " + path);
        std::vector<char> bytes(size);
        if (!file.seekg(0).read(bytes.data(), size)) throw runtime_error("Read failed: " + path);

        // 先解析图名和 I/O，再恢复已编译的 HTP 图，无需在手机上重新编译。
        const auto& sys = state->sys;
        check(sys.systemContextCreate(&metadata), "systemContextCreate");
        const QnnSystemContext_BinaryInfo_t* info = nullptr;
        Qnn_ContextBinarySize_t infoSize{};
        check(sys.systemContextGetBinaryInfo(metadata, bytes.data(), bytes.size(), &info,
                                             &infoSize), "systemContextGetBinaryInfo");
        switch (info->version) {
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1: inspect(info->contextBinaryInfoV1); break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2: inspect(info->contextBinaryInfoV2); break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3: inspect(info->contextBinaryInfoV3); break;
            default: throw runtime_error("Unsupported binary version");
        }
        const auto& api = state->api;
        check(api.contextCreateFromBinary(state->backend, state->device, nullptr, bytes.data(),
                                          bytes.size(), &context, nullptr), "contextCreateFromBinary " + path);
        check(api.graphRetrieve(context, name.c_str(), &graph), "graphRetrieve " + name);
    }
};

Runtime::Runtime() : state_(std::make_shared<State>()) { state_->init(); }
std::unique_ptr<Model> Runtime::load(const std::string& path) const {
    return std::unique_ptr<Model>(new Model(state_, path));
}
Model::Model(std::shared_ptr<Runtime::State> state, const std::string& path)
    : impl_(std::make_unique<Impl>()) {
    impl_->state = std::move(state);
    impl_->load(path);
}
Model::~Model() = default;
const std::vector<Model::Tensor>& Model::inputs() const { return impl_->in.views; }
const std::vector<Model::Tensor>& Model::outputs() const { return impl_->out.views; }
void Model::execute() {
    auto& m = *impl_;
    auto& in = m.in.descriptors;
    auto& out = m.out.descriptors;
    check(m.state->api.graphExecute(m.graph, in.data(), in.size(), out.data(), out.size(),
                                    nullptr, nullptr), "graphExecute " + m.name);
}
}  // namespace sparsetrack
