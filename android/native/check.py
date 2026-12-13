"""在同一个 Android HTP 进程中验证四个图，与 qnn-net-run 的 FP32 输出逐项比较。"""
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/qnn/512"
WORK = ROOT / "outputs/p0"
MODELS = {
    "image_encoder": ("high_res_0", "high_res_1", "image_embedding"),
    "memory_attention": ("conditioned",),
    "mask_decoder": ("masks", "scores", "pointers", "presence"),
    "memory_encoder": ("memory_features",),
}


def stage(folder):
    refs = {}
    for name, outputs in MODELS.items():
        # Encoder 使用当前 NCHW 参考输出，避免混用早期 NHWC 实验的结果。
        encoder = name == "image_encoder"
        src = DATA / ("context" if encoder else name)
        results = src / ("nchw" if encoder else "results")
        dst = folder / name
        dst.mkdir()
        shutil.copy(src / f"{name}_v81.bin", dst / "model.bin")
        lines = (src / ("nchw.txt" if encoder else "inputs.txt")).read_text().splitlines()
        with (dst / "cases.txt").open("w") as cases:
            for i, line in enumerate(lines):
                print(i, file=cases)
                for item in line.split():
                    key, raw = ("pixels", item) if encoder else item.split(":=")
                    shutil.copy((DATA if encoder else src) / raw, dst / f"{i}_{key}.raw")
                for key in outputs:
                    refs[f"{name}_{i}_{key}.raw"] = results / f"Result_{i}/{key}.raw"
    return refs


def adb(*args):
    subprocess.run(["adb", *args], check=True)


def main():
    subprocess.run(["bash", ROOT / "android/native/build.sh"], check=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        refs = stage(folder)
        shutil.copy(WORK / "build/qnn_check", folder)
        for lib in (DATA / "context/device").glob("libQnn*.so"):
            shutil.copy(lib, folder)
        # 每次使用独立目录，防止上一次运行的 RAW 被误判为本次结果。
        remote = "/data/local/tmp/sparsetrack-p0-" + folder.name
        try:
            adb("push", str(folder), remote)
            adb("shell", f"cd {remote} && mkdir out && chmod 755 qnn_check && "
                "LD_LIBRARY_PATH=$PWD ADSP_LIBRARY_PATH=$PWD ./qnn_check " + " ".join(MODELS))
            adb("pull", remote + "/out", str(folder / "out"))
        finally:
            adb("shell", "rm", "-rf", remote)

        failed = []
        for name, ref in refs.items():
            expected = np.fromfile(ref, np.float32)
            actual = np.fromfile(folder / "out" / name, np.float32)
            if expected.shape != actual.shape or not expected.size:
                raise ValueError(f"Invalid size: {name}")
            diff = np.abs(expected - actual)
            print(f"{name}: max_abs={diff.max():.6g} mae={diff.mean():.6g}")
            if not np.isfinite(diff).all() or diff.max() > 1e-5:
                failed.append(name)
        if failed or not refs:
            raise SystemExit(f"Failed: {failed}")
        print(f"PASS: {len(refs)} tensors")


if __name__ == "__main__":
    main()
