#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
sdk=${ANDROID_HOME:-$HOME/Library/Android/sdk}
ndk=${ANDROID_NDK_HOME:-$sdk/ndk/27.0.12077973}
cmake=${CMAKE_BIN_DIR:-$sdk/cmake/3.22.1/bin}
build=outputs/p0/build
"$cmake/cmake" -S android/native -B "$build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$cmake/ninja" -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release -DQNN_INCLUDE_DIR="${QNN_INCLUDE_DIR:-$PWD/outputs/p0/QNN}"
"$cmake/cmake" --build "$build"
