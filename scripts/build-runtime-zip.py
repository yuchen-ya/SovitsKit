"""Assemble a standalone Windows inference ZIP from pinned source and binary inputs."""

import argparse
import base64
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path("state/runtimes/gpt-sovits/source")
NODE = "node-v22.22.0-win-x64"
NODE_HASH = "c97fa376d2becdc8863fcd3ca2dd9a83a9f3468ee7ccf7a6d076ec66a645c77a"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def interpreter(prefix, stage, system_vc):
    """Use only recorded, verified files of the base interpreter, never its installed packages."""
    packages = []
    for meta in sorted((prefix / "conda-meta").glob("*.json")):
        record = json.loads(meta.read_text("utf-8"))
        if system_vc and record["name"] in {"vc14_runtime", "vcomp14", "ucrt"}:
            continue
        if not re.fullmatch(r"[a-z0-9_.-]+", record["name"]) or record["name"] in (".", ".."):
            raise ValueError("Invalid conda package name")
        count = 0
        for entry in record["paths_data"]["paths"]:
            path = Path(entry["_path"])
            if path.anchor or ".." in path.parts:
                raise ValueError("Conda file is outside the interpreter")
            dirs = path.parts[:-1]
            if "site-packages" in dirs or "__pycache__" in dirs or path.suffix == ".pyc":
                continue
            if not (dirs[:1] == ("Lib",) or dirs == ("DLLs",) or
                    (dirs in ((), ("Library", "bin")) and path.suffix.lower() == ".dll") or
                    path.as_posix() in ("python.exe", "LICENSE_PYTHON.txt")):
                continue
            src = prefix / path
            if not src.resolve().is_relative_to(prefix.resolve()):
                raise ValueError("Conda file resolves outside the interpreter")
            if digest(src) != (entry.get("sha256_in_prefix") or entry["sha256"]):
                raise ValueError(f"Unexpected interpreter file: {path}")
            copy(src, stage / "python" / path)
            count += 1
        if count:
            url = urlsplit(record["url"])
            if (url.scheme != "https" or url.hostname not in ("conda.anaconda.org", "mirrors.tuna.tsinghua.edu.cn")
                    or url.username or url.password or url.query or url.fragment or url.port):
                raise ValueError("A public conda-forge source URL is required for the binary inventory")
            if not re.fullmatch(r"/(?:anaconda/cloud/)?conda-forge/(?:win-64|noarch)/[\w.+-]+\.(?:conda|tar\.bz2)", url.path):
                raise ValueError("Unexpected conda-forge archive URL")
            packages.append({k: record[k] for k in ("name", "version", "build", "url", "sha256", "license")})
            licenses = Path(record["link"]["source"]) / "info/licenses"
            if licenses.is_dir():
                shutil.copytree(licenses, stage / "notices" / record["name"])
    return packages


def dependencies(args, stage):
    profile = args.profile
    lock = (ROOT / f"requirements/{profile}-inputs.lock.txt").read_text("utf-8")
    # Only the two deliberately selected local builds may replace a source pin.
    for name, filename in (("jieba", "jieba-0.42.1+sovitskit.1-py3-none-any.whl"),
                           ("jieba-fast", "jieba_fast-0.53-cp311-cp311-win_amd64.whl")):
        lock, count = re.subn(rf"^({name}==[^ ]+ --hash=sha256:)[0-9a-f]{{64}}$",
                              lambda m: m[1] + digest(args.frontend / filename), lock, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Missing source pin for {name}")
    lock = lock.replace("jieba==0.42.1 ", "jieba==0.42.1+sovitskit.1 ")
    locations = [args.frontend, args.wheelhouse]
    if profile == "cuda128":
        if not args.ort_dir:
            raise ValueError("The CUDA profile requires the native CUDA 12.8 ORT wheel")
        ort_pin = next(line for line in (ROOT / "requirements/ort-rtx50-cu128.txt").read_text().splitlines()
                       if line.startswith("onnxruntime-gpu=="))
        lock, count = re.subn(r"^onnxruntime-gpu==.*$", ort_pin, lock, flags=re.MULTILINE)
        if count != 1:
            raise ValueError("Expected one ORT entry in the CUDA profile")
        locations.append(args.ort_dir)
    lockfile = stage / "installed-wheels.lock.txt"
    lockfile.write_text(lock, encoding="utf-8")
    site = stage / "python/Lib/site-packages"
    cmd = [sys.executable, "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
           "--no-index", "--only-binary=:all:", "--ignore-installed", "--no-compile",
           "--require-hashes", "--target", site]
    for directory in locations:
        cmd.extend(["--find-links", directory])
    subprocess.run([*cmd, "-r", lockfile], check=True)
    # pip creates console-script launchers bound to the build interpreter.
    # The inference kit exposes only its own CLI.
    for subdir in ("Scripts", "bin"):
        folder = site / subdir
        if folder.exists():
            shutil.rmtree(folder)


def tools_and_source(args, stage, scratch):
    if digest(args.node_zip) != NODE_HASH:
        raise ValueError("Unexpected Node.js Windows x64 archive")
    with ZipFile(args.node_zip) as z:
        for name in ("node.exe", "LICENSE"):
            with z.open(f"{NODE}/{name}") as src:
                dest = stage / "node" / name
                dest.parent.mkdir(exist_ok=True)
                with dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
    # Validate against this checkout, not an allowlist supplied by the archive.
    pkg = json.loads((ROOT / "package.json").read_text("utf-8"))
    allowed = {"README.md", "LICENSE", "package.json", "THIRD_PARTY_NOTICES.md"}
    for pattern in pkg["files"]:
        allowed.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file())
    with tarfile.open(args.sdk, "r:gz") as tar:
        seen = set()
        for member in tar:
            name = member.name.removeprefix("package/")
            if not member.isfile() or member.name != "package/" + name or name not in allowed or name in seen:
                raise ValueError("Unexpected or duplicate member in SDK archive")
            with tar.extractfile(member) as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != digest(ROOT / name):
                    raise ValueError(f"SDK differs from current build: {name}")
            seen.add(name)
        if seen != allowed:
            raise ValueError("Incomplete SDK archive")
        tar.extractall(stage / "sdk", filter="data")
    pin = json.loads((ROOT / "upstream-lock.json").read_text("utf-8"))["python"]
    snapshot = scratch / "source.tar"
    subprocess.run(["git", "-C", args.checkout, "archive", "-o", snapshot, pin["commit"],
                    "LICENSE", "config.py", "GPT_SoVITS", "tools"], check=True)
    with tarfile.open(snapshot) as tar:
        members = [m for m in tar if m.isfile() and "/vendor/" not in m.name
                   and "/pretrained_models/" not in m.name and not m.name.endswith(".gitignore")]
        tar.extractall(stage / SOURCE, members=members, filter="data")
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/apply-upstream-patch.py"), str(stage / SOURCE),
                    "--patch", str(ROOT / "patches/gpt-sovits-e91506f1.patch")], check=True)
    for folder in ("text/G2PWModel", "pretrained_models/sv", "pretrained_models/fast_langdetect"):
        (stage / SOURCE / "GPT_SoVITS" / folder).mkdir(parents=True, exist_ok=True)
    return pin


def configuration(stage, profile):
    config = dict(schemaVersion=1, backend="python", device="cpu" if profile == "cpu" else "cuda",
                  acceleration="none", cacheSpeaker=True, threads=4, timeoutMs=600000,
                  python="python/python.exe", source=SOURCE.as_posix(), stateDir="state",
                  models=dict(gpt="models/s1v3.ckpt", sovits="models/s2Gv2ProPlus.pth",
                              bert="models/chinese-roberta-wwm-ext-large", hubert="models/chinese-hubert-base"),
                  reference=dict(audio="models/reference.wav", text="填写参考音频的逐字文本。", language="zh"))
    (stage / "models").mkdir()
    json_file(stage / "sovitskit.local.json", config)
    (stage / "sovitskit.cmd").write_text(
        '@echo off\n"%~dp0node\\node.exe" "%~dp0sdk\\package\\dist\\cli.js" %* --config "%~dp0sovitskit.local.json"\n',
        encoding="ascii")
    (stage / "开始使用.txt").write_text(
        "Windows x64  " + config["device"] + "\n"
        "1. 按 sdk/package/docs/models.md 下载模型。G2PW、sv 和 fast_langdetect 的放置目录已在 "
        "state/runtimes/gpt-sovits/source/GPT_SoVITS 下创建。\n"
        "2. 编辑 sovitskit.local.json 的模型、参考 WAV 路径和参考文本。\n"
        "3. 在此目录的 PowerShell 执行：\n"
        '.\\sovitskit.cmd doctor\n.\\sovitskit.cmd synth --text "你好。" --out hello.wav --stream\n'
        ".\\sovitskit.cmd serve --port 9879\n"
        "接入已有应用可直接使用此配置。CUDA 包需要兼容的 NVIDIA 驱动。\n", encoding="utf-8-sig")


def include(path):
    # Exclude sample audio, unrelated model fixtures and compiler artifacts from wheels.
    suffix = path.suffix.lower()
    if path.as_posix() in {
        "python/Lib/site-packages/torch/lib/cusolverMg64_11.dll",
        "python/Lib/site-packages/torch/lib/nvperf_host.dll",
    }:
        return False
    if "test" in path.parts and suffix in {".pem", ".key"}:
        return False
    if suffix == ".pth":
        return len(path.parts) == 4 and path.parts[:3] == ("python", "Lib", "site-packages")
    return suffix not in {".wav", ".flac", ".mp3", ".ogg", ".onnx", ".ftz", ".ckpt", ".pt",
                          ".safetensors", ".plan", ".pdb", ".lib", ".pyc"} and "__pycache__" not in path.parts


def replace_wheel_file(stage, name, record_path, contents):
    """Keep installed file metadata consistent when swapping a native binary."""
    site = stage / "python/Lib/site-packages"
    target = site / name
    original = digest(target)
    target.write_bytes(contents)
    sha = digest(target)
    record = site / record_path
    with record.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    entries = [row for row in rows if row[0] == name]
    if len(entries) != 1:
        raise ValueError(f"Expected one entry for {name} in {record_path}")
    encoded = base64.urlsafe_b64encode(bytes.fromhex(sha)).decode("ascii").rstrip("=")
    entries[0][1:] = ["sha256=" + encoded, str(target.stat().st_size)]
    with record.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    return dict(path="python/Lib/site-packages/" + name, originalSha256=original, sha256=sha)


def binary_replacements(args, stage):
    overlays = []
    if args.system_vc:
        site = stage / "python/Lib/site-packages"
        alias = b"msvcp140-8f141b4454fa78db34bc1f28c571b4da.dll"
        path = "llvmlite/binding/llvmlite.dll"
        binary = (site / path).read_bytes()
        if binary.count(alias + b"\0") != 1:
            raise ValueError("Unexpected llvmlite VC runtime import")
        binary = binary.replace(alias + b"\0", b"msvcp140.dll".ljust(len(alias) + 1, b"\0"))
        entry = replace_wheel_file(stage, path, "llvmlite-0.46.0.dist-info/RECORD", binary)
        overlays.append(dict(entry, change="Use the system VC runtime import name"))
        loader = (b'"""SovitsKit distribution: load the user-installed Visual C++ runtime."""\n'
                  b'from ctypes import WinDLL\n\n'
                  b'WinDLL("vcomp140.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32\n'
                  b'WinDLL("msvcp140.dll", winmode=0x800)\n')
        entry = replace_wheel_file(stage, "sklearn/_distributor_init.py",
                                   "scikit_learn-1.7.2.dist-info/RECORD", loader)
        overlays.append(dict(entry, change="Load the Microsoft runtime from System32"))
        for name in ["llvmlite.libs/" + alias.decode("ascii"), "sklearn/.libs/vcomp140.dll", "sklearn/.libs/msvcp140.dll"]:
            (site / name).unlink()
    if args.sndfile_dll:
        source = "notices/sources/libsndfile-1.2.2-sovitskit-core-source.zip"
        copy(args.sndfile_source, stage / source)
        entry = replace_wheel_file(stage, "_soundfile_data/libsndfile_x64.dll",
                                   "soundfile-0.13.1.dist-info/RECORD", args.sndfile_dll.read_bytes())
        overlays.append(dict(entry, source=source, sourceSha256=digest(args.sndfile_source)))
    if args.soxr_wheel:
        source = "notices/sources/soxr-1.0.0-sovitskit-source.zip"
        copy(args.soxr_source, stage / source)
        member = "soxr/soxr_ext.cp311-win_amd64.pyd"
        with ZipFile(args.soxr_wheel) as wheel:
            entry = replace_wheel_file(stage, member, "soxr-1.0.0.dist-info/RECORD", wheel.read(member))
        overlays.append(dict(entry, source=source, sourceSha256=digest(args.soxr_source),
                             wheelSha256=digest(args.soxr_wheel)))
    if args.intel_openmp:
        sha = digest(args.intel_openmp)
        if sha != "a4212c4aec3e528864d56d8b0c87103cd5c21a888d1985124909a1f85624a449":
            raise ValueError("Unexpected Intel OpenMP NuGet input")
        url = "https://api.nuget.org/v3-flatcontainer/intelopenmp.redist.win/2025.3.0.640/intelopenmp.redist.win.2025.3.0.640.nupkg"
        tag = "cpu" if args.profile == "cpu" else "cu128"
        with ZipFile(args.intel_openmp) as package:
            for name in ("libiomp5md.dll", "libiompstubs5md.dll"):
                member = "runtimes/win-x64/native/" + name
                entry = replace_wheel_file(stage, "torch/lib/" + name, f"torch-2.9.1+{tag}.dist-info/RECORD",
                                           package.read(member))
                overlays.append(dict(entry, url=url, sourceSha256=sha, member=member))
    return overlays


def prune_wheel_records(stage):
    site = stage / "python/Lib/site-packages"
    for file in site.glob("*.dist-info/RECORD"):
        with file.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        kept = []
        for row in rows:
            name = Path(row[0])
            if name.anchor or ".." in name.parts:
                continue  # pip-generated launchers are excluded from this runtime
            path = site / name
            if path.is_file() and include(path.relative_to(stage)):
                kept.append(row)
        if kept != rows:
            with file.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows(kept)


def notice_files(profile):
    notices = ROOT / "scripts/runtime-notices"
    for item in sorted(notices.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(notices)
        area, name = rel.parts[0], item.name
        if area == "nvidia" and (profile != "cuda128" or not name.startswith(("cuda-", "cudnn-"))):
            continue
        if area == "native" and (name.startswith(("intel_", "intel-community-", "nuget-", "AUDIT-", "FOLLOWUP-"))
                                 or item.suffix != ".txt"):
            continue
        if area == "audio" and (name.endswith((".json", ".py", ".ps1")) or name == "README.md"):
            continue
        yield item, rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("cpu", "cuda128"))
    for arg in ("prefix", "checkout", "wheelhouse", "frontend", "node-zip", "sdk", "work", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--ort-dir", type=Path)
    parser.add_argument("--sndfile-dll", type=Path, help="Locally built libsndfile 1.2.2 core decoder")
    parser.add_argument("--sndfile-source", type=Path, help="Corresponding source ZIP for the supplied decoder")
    parser.add_argument("--intel-openmp", type=Path, help="Official intelopenmp.redist.win 2025.3.0.640 NuGet package")
    parser.add_argument("--soxr-wheel", type=Path, help="Locally rebuilt SoXR 1.0.0 Windows cp311 wheel")
    parser.add_argument("--soxr-source", type=Path, help="Source and build recipe for the supplied SoXR wheel")
    parser.add_argument("--system-vc", action="store_true", help="Use the Windows UCRT and the installed x64 VC++ redistributable")
    args = parser.parse_args()
    if bool(args.sndfile_dll) != bool(args.sndfile_source):
        parser.error("Supply both the decoder DLL and its corresponding source archive")
    if bool(args.soxr_wheel) != bool(args.soxr_source):
        parser.error("Supply both the SoXR wheel and its corresponding source archive")
    if sys.version_info[:2] != (3, 11) or sys.platform != "win32":
        parser.error("Use Windows x64 CPython 3.11")
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=False)
    partial = args.out.with_suffix(".zip.part")
    if args.out.exists() or partial.exists():
        parser.error("Choose a new archive path")
    stage = args.work / "stage"
    stage.mkdir()
    conda = interpreter(args.prefix, stage, args.system_vc)
    dependencies(args, stage)
    overlays = binary_replacements(args, stage)
    prune_wheel_records(stage)
    upstream = tools_and_source(args, stage, args.work)
    configuration(stage, args.profile)
    if args.system_vc:
        with (stage / "开始使用.txt").open("a", encoding="utf-8") as guide:
            guide.write("系统依赖：Windows 10/11 x64，Microsoft Visual C++ v14 x64 运行库 14.51 或更新。"
                        "缺少运行库时请从微软安装：https://aka.ms/vc14/vc_redist.x64.exe\n")
    json_file(stage / "runtime-components.json", dict(profile=args.profile, conda=conda,
              upstream=upstream, node=dict(url=f"https://nodejs.org/dist/v22.22.0/{NODE}.zip", sha256=NODE_HASH),
              sdk=dict(filename=args.sdk.name, sha256=digest(args.sdk)),
              wheels="installed-wheels.lock.txt", wheelSources="sdk/package/requirements/", binaryReplacements=overlays,
              systemVisualCpp=args.system_vc))
    print("Compressing " + args.profile, flush=True)
    with ZipFile(partial, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        for path in stage.rglob("*"):
            rel = path.relative_to(stage)
            if path.is_file() and include(rel):
                archive.write(path, rel.as_posix())
            elif path.is_dir() and not any(path.iterdir()):
                archive.mkdir(rel.as_posix() + "/")
        for item, rel in notice_files(args.profile):
            archive.write(item, "notices/supplemental/" + rel.as_posix())
    partial.rename(args.out)
    print(f"{digest(args.out)}  {args.out.name}", flush=True)


if __name__ == "__main__":
    main()
