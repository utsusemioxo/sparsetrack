#!/usr/bin/env bash
# Run on the Mac. Use OrbStack for DLC conversion and SM8850 for HTP compilation.
set -euo pipefail
cd "$(dirname "$0")/.."
size=${1:-512}
case "$size" in
    512|768|1024) ;;
    *) echo "Usage: bash qnn/convert_encoder.sh [512|768|1024] [native|sigmoid]" >&2; exit 2 ;;
esac
root="outputs/qnn/$size"
ctx="$root/context"
remote="/data/local/tmp/sparsetrack-qnn$size"
soc=$(adb shell getprop ro.soc.model | tr -d '\r')
if [[ "$soc" != SM8850 ]]; then
    echo "Expected SM8850 for soc_model=87, got $soc" >&2
    exit 1
fi

echo "[1/4] HF -> ONNX and FP32 comparison"
case ${2:-native} in
    native) set -- ;;
    sigmoid) set -- --htp-gelu ;;
    *) echo "Expected native or sigmoid" >&2; exit 2 ;;
esac
uv run --frozen python tools/export_image_encoder.py --resolution "$size" "$@"
mkdir -p "$ctx/device"
cp qnn/{backend_config,htp_config}.json "$ctx/"
echo pixels_nchw.raw > "$ctx/nchw.txt"

echo "[2/4] ONNX -> FP16 DLC on Ubuntu"
orb -m "${QNN_VM:-ubuntu24}" bash -s -- "/mnt/mac$PWD/$root" <<'VM'
set -e
source "$HOME/qnn/activate.sh"
set -uo pipefail
cd "$1"
# Automatic simplification triggers ErfDummyLayoutInferer on QAIRT 2.48.40.
qairt-converter --input_network image_encoder.onnx --output_path image_encoder.dlc \
    --float_bitwidth 16 --onnx_skip_simplification
test -s image_encoder.dlc
sdk=$QAIRT_SDK_ROOT
cp "$sdk"/bin/aarch64-android/{qnn-context-binary-generator,qnn-net-run} \
   "$sdk"/lib/aarch64-android/libQnn{Htp,HtpPrepare,HtpNetRunExtensions,HtpV81Stub,ModelDlc,System}.so \
   "$sdk"/lib/hexagon-v81/unsigned/libQnnHtpV81{,Skel}.so context/device/
VM

echo "[3/4] Compile V81 context and run the first frame on HTP"
adb shell mkdir -p "$remote"
adb push "$ctx/device"/{qnn-*,libQnn*.so} "$ctx"/{backend_config.json,htp_config.json,nchw.txt} \
    "$root"/{image_encoder.dlc,pixels_nchw.raw} "$remote/"
adb shell "cd $remote && sh -s" <<'ANDROID'
set -e
chmod 755 qnn-context-binary-generator qnn-net-run
export LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD
./qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
    --dlc_path image_encoder.dlc --config_file backend_config.json \
    --binary_file image_encoder_v81 --output_dir .
./qnn-net-run --backend libQnnHtp.so --retrieve_context image_encoder_v81.bin \
    --input_list nchw.txt --output_dir nchw
ANDROID
adb pull "$remote/image_encoder_v81.bin" "$ctx/"
mkdir -p "$ctx/nchw/Result_0"
for name in high_res_0 high_res_1 image_embedding; do
    adb pull "$remote/nchw/Result_0/$name.raw" "$ctx/nchw/Result_0/"
done

echo "[4/4] HTP vs HF (NCHW)"
uv run --frozen python tools/check_qnn_encoder.py "$root" --min-cosine 0.99
