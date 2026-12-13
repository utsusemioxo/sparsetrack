#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(adb shell getprop ro.soc.model | tr -d '\r') == SM8850 ]] || exit 1
profile=${1:-sustained_high_performance}
level=${2:-basic}
case "$profile" in burst|sustained_high_performance) ;; *) exit 2 ;; esac
modules=(image_encoder memory_attention mask_decoder memory_encoder)
case "$level" in
    basic) count=110 ;;
    detailed) count=6; modules=(image_encoder memory_attention) ;;
    *) exit 2 ;;
esac
out="outputs/qnn/512/bench/$(date +%Y%m%d-%H%M%S)-$profile-$level"
run="perf-${out##*/}"
mkdir -p "$out"
echo "$out"
base=/data/local/tmp/sparsetrack-qnn512
for name in "${modules[@]}"; do
    dir=$name
    list=inputs.txt
    case "$name" in
        image_encoder) dir=.; list=nchw.txt ;;
        memory_attention) dir=attention ;;
    esac
    adb shell "cd $base && sh -s $dir $name $list $profile $level $count $run" <<'ANDROID'
set -e
export LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD
runner=$PWD/qnn-net-run
cd "$1"
"$runner" --backend libQnnHtp.so --retrieve_context "${2}_v81.bin" \
    --input_list "$3" --profiling_level "$5" --perf_profile "$4" \
    --num_inferences "$6" --keep_num_outputs 0 --output_dir "$PWD/$7"
ANDROID
    adb pull "$base/$dir/$run/qnn-profiling-data_0.log" "$out/$name.log"
done
orb -m "${QNN_VM:-ubuntu24}" bash -s -- "/mnt/mac$PWD/$out" <<'VM'
set -e
source ~/qnn/activate.sh
cd "$1"
for f in *.log; do
    qnn-profile-viewer --input_log "$f" --output "${f%.log}.csv" > "${f%.log}.txt"
done
VM
if [[ $level == basic ]]; then
    uv run --frozen python tools/summarize_qnn.py "$out"
else
    uv run --frozen python tools/summarize_qnn_ops.py "$out"
fi
