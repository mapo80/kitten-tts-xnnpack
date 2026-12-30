"""Package the user downloads, the exact weights and the optional SDK from explicit paths.

python tools/release.py [output directory]
"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path


def files(root, paths):
    for name in paths:
        path = root / name
        if not path.exists():
            raise FileNotFoundError(path)
        if path.is_file():
            yield path, path.relative_to(root)
        else:
            for f in sorted(path.rglob("*")):
                if (
                    f.is_file()
                    and not f.name.startswith(".")
                    and "__pycache__" not in f.parts
                ):
                    yield f, f.relative_to(root)


def archive(dest, entries):
    with zipfile.ZipFile(dest, "w") as z:
        for path, name in entries:
            info = zipfile.ZipInfo(name.as_posix())
            info.external_attr = (
                0o100755
                if path.suffix == ".sh" or path.name == "kitten.mjs"
                else 0o100644
            ) << 16
            z.writestr(
                info,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    return hashlib.sha256(dest.read_bytes()).hexdigest() + "  " + dest.name + "\n"


def main(sdk, dest):
    root = Path(".")
    dest.mkdir(exist_ok=True)
    approved = json.loads(Path("lib/approved.json").read_text())
    for name, digest in approved.items():
        if hashlib.sha256((Path("models") / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unverified release asset {name}")
    if json.loads(Path("models/sha256.json").read_text()) != approved:
        raise ValueError("Invalid manifest")
    common = ["LICENSE", "NOTICE", "licenses"]
    model = [
        "models/" + name for name in [*approved, "sha256.json", "NOTICE", "LICENSE"]
    ]
    runtime = [
        *common,
        "README.md",
        "lib",
        "bin",
        "package.json",
        "benchmark",
        "conversion/cases.json",
        "tools/benchmark.mjs",
        "tools/memory.mjs",
        "tests/speech.test.mjs",
        "dist/kitten.mjs",
        "dist/kitten.wasm",
        "dist/kitten-relaxed.wasm",
        "dist/xnnrt-run.cjs",
        "dist/xnnrt-run.wasm",
    ]
    checks = archive(dest / "kitten-it.zip", files(root, model))
    checks += archive(dest / "kitten-runtime.zip", files(root, runtime))
    weights = ["build/weights/weights.npz", "build/weights/weights.json"]
    checks += archive(dest / "kitten-it-weights.zip", files(root, weights))
    libs = [
        "lib/lib" + x + ".a"
        for x in ["XNNPACK", "xnnpack-microkernels-prod", "pthreadpool", "cpuinfo"]
    ]
    build = [
        (path, Path("build/xnnpack") / name)
        for path, name in files(
            sdk, [*libs, "include/pthreadpool.h", "include/xnnpack.h"]
        )
    ]
    build.extend((path, Path("build") / name) for path, name in files(root, common))
    checks += archive(dest / "xnnpack-sdk.zip", build)
    (dest / "SHA256SUMS").write_text(checks)


if __name__ == "__main__":
    main(Path("build/xnnpack"), Path(sys.argv[1] if len(sys.argv) > 1 else "release"))
