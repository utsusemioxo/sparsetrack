#!/bin/bash
set -eu
ort=${ORT_DIR:-/tmp/edgeort}
ndk=${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/27.0.12077973}
lib="$ort/jni/arm64-v8a"
"$ndk/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android28-clang++" \
    -std=c++17 -O2 -static-libstdc++ -I"$ort/headers" android/check.cpp \
    -L"$lib" -lonnxruntime -o outputs/mobile/check
remote=/data/local/tmp/sparsetrack-hf
adb shell mkdir -p "$remote"
adb push outputs/mobile/{check,step{0..2}.onnx,point.raw,{frame,ref}{0..3}.raw} "$lib/libonnxruntime.so" "$remote/"
adb shell "cd $remote && chmod 755 check && LD_LIBRARY_PATH=. ./check"
