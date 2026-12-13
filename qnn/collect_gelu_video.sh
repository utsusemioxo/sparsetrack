#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(adb shell getprop ro.soc.model | tr -d '\r') == SM8850 ]] || exit 1
root=outputs/qnn/512
out=$root/gelu_video
base=/data/local/tmp/sparsetrack-qnn512
tmp=$(adb shell "mktemp -d $base/gelu.XXXXXXXX" | tr -d '\r')
[[ $tmp =~ ^/data/local/tmp/sparsetrack-qnn512/gelu\.[A-Za-z0-9]+$ ]] || exit 1
trap 'adb shell "rm -rf $tmp"' EXIT
adb push "$out"/inputs/. "$tmp/" 2>"$out/upload.log"
for variant in native sigmoid; do
    src=context
    if [[ $variant == sigmoid ]]; then src=sigmoid_backup; fi
    adb push "$root/$src/image_encoder_v81.bin" "$tmp/$variant.bin"
    adb shell "cd $tmp && LD_LIBRARY_PATH=$base ADSP_LIBRARY_PATH=$base ../qnn-net-run --backend libQnnHtp.so --retrieve_context $variant.bin --input_list frames.txt --output_dir $variant" >"$out/$variant.log"
    mkdir -p "$out/$variant"
    adb pull "$tmp/$variant/." "$out/$variant/" 2>"$out/$variant-pull.log"
    test -s "$out/$variant/Result_299/image_embedding.raw"
    echo "$variant complete"
done
