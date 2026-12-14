#include "tracker.h"
#include <android/bitmap.h>
#include <jni.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

using namespace sparsetrack;
namespace {
std::string utf(JNIEnv* env, jstring value) {
    auto s = env->GetStringUTFChars(value, nullptr);
    if (!s) throw std::runtime_error("Invalid path");
    std::string path(s);
    env->ReleaseStringUTFChars(value, s);
    return path;
}

struct Session {
    std::unique_ptr<Tracker> tracker;
    std::array<float, 256> matrix, positive, padding;
    std::vector<Half> pixels = std::vector<Half>(3*512*512);

    explicit Session(const std::string& dir) {
        auto c = std::make_unique<Constants>();
        std::ifstream f(dir + "/params", std::ios::binary);
        auto read = [&](auto& dest) {
            for (auto& element : dest) {
                float value;
                if (!f.read(reinterpret_cast<char*>(&value), sizeof(value)))
                    throw std::runtime_error("Invalid model parameters");
                element = value;
            }
        };
        read(c->position); read(c->temporal); read(c->noMemory); read(c->noObject);
        read(c->emptyPrompt); read(matrix); read(positive); read(padding);
        tracker = std::make_unique<Tracker>(dir, *c);
    }

    void start(float x, float y) {
        // 输入是画面内归一化坐标。HF 正点编码包含 Fourier 特征、正点权重与一个 padding token。
        std::array<Half, 512> prompt;
        x = 2 * (x + .5f / 512) - 1;
        y = 2 * (y + .5f / 512) - 1;
        for (int i = 0; i < 128; ++i) {
            float z = 6.283185307f * (x * matrix[i] + y * matrix[i + 128]);
            prompt[i] = std::sin(z) + positive[i];
            prompt[i+128] = std::cos(z) + positive[i+128];
        }
        std::copy(padding.begin(), padding.end(), prompt.begin()+256);
        tracker->restart(prompt);
    }
};
void error(JNIEnv* env, const std::exception& e) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_sparsetrack_MainActivity_create(JNIEnv* env, jclass, jstring files, jstring libs) try {
    setenv("ADSP_LIBRARY_PATH", utf(env, libs).c_str(), 1);
    return reinterpret_cast<jlong>(new Session(utf(env, files)));
} catch (const std::exception& e) { error(env, e); return 0; }

extern "C" JNIEXPORT void JNICALL
Java_dev_sparsetrack_MainActivity_destroy(JNIEnv*, jclass, jlong id) {
    delete reinterpret_cast<Session*>(id);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_sparsetrack_MainActivity_start(JNIEnv*, jclass, jlong id, jfloat x, jfloat y) {
    reinterpret_cast<Session*>(id)->start(x, y);
}

extern "C" JNIEXPORT jdouble JNICALL
Java_dev_sparsetrack_MainActivity_process(JNIEnv* env, jclass, jlong id, jobject bitmap, jintArray mask) try {
    auto& s = *reinterpret_cast<Session*>(id);
    AndroidBitmapInfo info{};
    void* data = nullptr;
    if (AndroidBitmap_getInfo(env, bitmap, &info) || info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width != 512 || info.height != 512 || AndroidBitmap_lockPixels(env, bitmap, &data))
        throw std::runtime_error("Expected 512 RGBA bitmap");
    // Android 的 stride 可能包含行尾对齐。按行读取，直接写成 FP16 NCHW。
    constexpr float mean[] = {.485f,.456f,.406f}, sd[] = {.229f,.224f,.225f};
    for (int y = 0; y < 512; ++y) {
        auto row = static_cast<uint8_t*>(data) + y * info.stride;
        for (int x = 0; x < 512; ++x)
            for (int c = 0; c < 3; ++c)
                s.pixels[(c*512+y)*512+x] = (row[4*x+c]/255.f-mean[c])/sd[c];
    }
    AndroidBitmap_unlockPixels(env, bitmap);
    auto r = s.tracker->process(s.pixels.data(), s.pixels.size());
    std::array<jint, 128*128> colors;
    for (size_t i = 0; i < colors.size(); ++i)
        colors[i] = r.logits[i] > 0 ? 0x94ff2029 : 0;
    env->SetIntArrayRegion(mask, 0, colors.size(), colors.data());
    return r.imageMs + r.attentionMs + r.decoderMs + r.writerMs;
} catch (const std::exception& e) { error(env, e); return 0; }
