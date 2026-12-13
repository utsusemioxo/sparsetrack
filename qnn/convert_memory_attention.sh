#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(adb shell getprop ro.soc.model | tr -d '\r') == SM8850 ]] || exit 1
uv run --frozen python tools/export_memory_attention.py
root=outputs/qnn/512/memory_attention
orb -m "${QNN_VM:-ubuntu24}" bash -s -- "/mnt/mac$PWD/$root" <<'VM'
set -e
source ~/qnn/activate.sh
cd "$1"
qairt-converter --input_network memory_attention.onnx --output_path memory_attention.dlc \
    --float_bitwidth 16 --onnx_skip_simplification
VM
remote=/data/local/tmp/sparsetrack-qnn512/attention
adb shell mkdir -p "$remote"
adb push outputs/qnn/512/context/device/{libQnn*.so,qnn-*} qnn/{backend_config,htp_config}.json \
    "$root"/{inputs.txt,memory_attention.dlc,*.raw} "$remote/"
adb shell "cd $remote && sh -s" <<'ANDROID'
set -e
chmod 755 qnn-net-run qnn-context-binary-generator
export LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD
./qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
    --dlc_path memory_attention.dlc --config_file backend_config.json \
    --binary_file memory_attention_v81 --output_dir .
./qnn-net-run --backend libQnnHtp.so --retrieve_context memory_attention_v81.bin \
    --input_list inputs.txt --output_dir results
ANDROID
adb pull "$remote/memory_attention_v81.bin" "$root/"
adb pull "$remote/results" "$root/"
uv run --frozen python tools/check_memory_attention.py
