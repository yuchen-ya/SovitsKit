"""Build the optional Windows Chinese tokenizer wheel archive from locked inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
from zipfile import ZipFile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    parser.add_argument("output_zip", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11) or sysconfig.get_platform() != "win-amd64":
        parser.error("Build with CPython 3.11 on Windows x64")
    if args.output_zip.exists():
        parser.error("Choose a new output archive")

    root = Path(__file__).resolve().parents[1]
    requirements = root / "requirements"
    catalogue = json.loads((requirements / "cpu-inputs.sources.json").read_text("utf-8"))
    entries = {entry["name"]: entry for entry in catalogue["files"]}
    wheels = {"jieba": "jieba-0.42.1+sovitskit.1-py3-none-any.whl",
              "jieba-fast": "jieba_fast-0.53-cp311-cp311-win_amd64.whl"}
    sources = []
    for name in wheels:
        entry = entries[name]
        path = args.wheelhouse / entry["filename"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Source hash mismatch: {path}")
        sources.append(path.resolve())

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        stage = work / "wheels"
        stage.mkdir()
        # SovitsKit uses dictionary segmentation. The upstream optional Paddle
        # backend contains trained LAC parameters with extensionless filenames.
        for index, source in enumerate(sources):
            with tarfile.open(source) as archive:
                members = [entry for entry in archive if not entry.name.endswith(".pyc")
                           and "/lac_small/" not in entry.name]
                archive.extractall(work, members=members, filter="data")
            sources[index] = work / source.name.removesuffix(".tar.gz")
        jieba = work / "jieba-0.42.1"
        setup = jieba / "setup.py"
        recipe = setup.read_bytes()
        paddle = b", 'lac_small/*.py','lac_small/*.dic', 'lac_small/model_baseline/*'"
        if recipe.count(paddle) != 1 or recipe.count(b"version='0.42.1'") != 1:
            raise ValueError("Unexpected jieba source layout")
        setup.write_bytes(recipe.replace(paddle, b"").replace(b"version='0.42.1'", b"version='0.42.1+sovitskit.1'"))
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
                        "--no-build-isolation", "--no-cache-dir", "--wheel-dir", stage,
                        *sources], check=True)
        for filename in wheels.values():
            with ZipFile(stage / filename) as archive:
                if any("/lac_small/" in name or name.endswith(".pyc") for name in archive.namelist()):
                    raise ValueError(f"Unexpected model or bytecode in {filename}")
        # Preserve the complete backend locks, changing only the two built artifacts.
        for profile in ("cpu", "cuda128"):
            lock = (requirements / f"{profile}-inputs.lock.txt").read_text("utf-8")
            for name, filename in wheels.items():
                original = entries[name]["sha256"]
                if lock.count(original) != 1:
                    raise ValueError(f"Expected exactly one {name} input in {profile}")
                lock = lock.replace(original, digest(stage / filename))
            lock = lock.replace("jieba==0.42.1 ", "jieba==0.42.1+sovitskit.1 ")
            (stage / f"{profile}-wheels.lock.txt").write_text(lock, encoding="utf-8")

        temporary = args.output_zip.with_suffix(".zip.part")
        with ZipFile(temporary, "x") as archive:
            for item in sorted(stage.iterdir()):
                archive.write(item, item.name)
            archive.write(root / "licenses/jieba-MIT.txt", "jieba-MIT.txt")
            archive.writestr("BUILD.txt", "jieba 0.42.1+sovitskit.1 omits the optional Paddle LAC backend and its model parameters.\n")
            for name in wheels:
                entry = entries[name]
                archive.writestr(f"{name}-source.txt", f"{entry['url']}\nSHA256 {entry['sha256']}\n")
        temporary.rename(args.output_zip)
    print(f"{digest(args.output_zip)}  {args.output_zip.name}")


if __name__ == "__main__":
    main()
