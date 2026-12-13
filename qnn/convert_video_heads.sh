#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(adb shell getprop ro.soc.model | tr -d '\r') == SM8850 ]] || exit 1
uv run --frozen python tools/export_video_heads.py
for name in mask_decoder memory_encoder; do
    root=outputs/qnn/512/$name
    orb -m "${QNN_VM:-ubuntu24}" bash -s -- "/mnt/mac$PWD/$root" "$name" <<'VM'
set -e
source ~/qnn/activate.sh
cd "$1"
qairt-converter --input_network "$2.onnx" --output_path "$2.dlc" \
    --float_bitwidth 16 --onnx_skip_simplification
VM
    remote="/data/local/tmp/sparsetrack-qnn512/$name"
    adb shell mkdir -p "$remote"
    adb push qnn/{backend_config,htp_config}.json "$root"/{inputs.txt,"$name.dlc",*.raw} "$remote/"
    adb shell "cd $remote && sh -s $name" <<'ANDROID'
set -e
export LD_LIBRARY_PATH=$(dirname "$PWD")
export ADSP_LIBRARY_PATH=$LD_LIBRARY_PATH
../qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
    --dlc_path "$1.dlc" --config_file backend_config.json --binary_file "${1}_v81" --output_dir .
../qnn-net-run --backend libQnnHtp.so --retrieve_context "${1}_v81.bin" \
    --input_list inputs.txt --output_dir results
ANDROID
    adb pull "$remote/${name}_v81.bin" "$root/"
    adb pull "$remote/results" "$root/"
done
uv run --frozen python tools/check_video_heads.py
