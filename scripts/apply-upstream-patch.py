"""MIT. Zero-dependency, idempotent unified-diff applier for pinned GPT-SoVITS e91506f1."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple, Optional

DEFAULT_PATCH = Path(__file__).resolve().parents[1] / "patches" / "gpt-sovits-e91506f1.patch"
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(RuntimeError):
    """Raised when a patch cannot be cleanly parsed or applied."""


class Hunk(NamedTuple):
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: list
    new_lines: list


class FilePatch(NamedTuple):
    path: str
    hunks: list


def parse_unified_diff(patch_text: str):
    lines = patch_text.replace("\r\n", "\n").splitlines(keepends=True)
    i = 0
    n = len(lines)
    file_patches: list[FilePatch] = []

    while i < n:
        line = lines[i]
        if line.startswith("--- "):
            if i + 1 >= n or not lines[i + 1].startswith("+++ "):
                raise PatchError(f"Malformed diff header at line {i + 1}")
            old_header = lines[i][4:].strip().split("\t")[0]
            new_header = lines[i + 1][4:].strip().split("\t")[0]
            rel_path = new_header[2:] if new_header.startswith("b/") else new_header
            if rel_path == "/dev/null" or old_header == "/dev/null":
                raise PatchError("File creation/deletion diffs are not supported by this applier")
            if rel_path.startswith("/") or ".." in Path(rel_path).parts:
                raise PatchError(f"Unsafe patch target path: {rel_path}")
            i += 2
            hunks: list[Hunk] = []
            while i < n and lines[i].startswith("@@ "):
                m = HUNK_RE.match(lines[i])
                if not m:
                    raise PatchError(f"Malformed hunk header at line {i + 1}: {lines[i]!r}")
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                i += 1
                old_lines: list[str] = []
                new_lines: list[str] = []
                last_tag = ""
                while i < n:
                    hl = lines[i]
                    if hl.startswith("@@ ") or hl.startswith("--- ") or hl.startswith("diff "):
                        break
                    if hl.startswith(" "):
                        content = hl[1:]
                        old_lines.append(content)
                        new_lines.append(content)
                        last_tag = " "
                    elif hl.startswith("-"):
                        old_lines.append(hl[1:])
                        last_tag = "-"
                    elif hl.startswith("+"):
                        new_lines.append(hl[1:])
                        last_tag = "+"
                    elif hl.startswith("\\ No newline at end of file"):
                        if last_tag in (" ", "-") and old_lines and old_lines[-1].endswith("\n"):
                            old_lines[-1] = old_lines[-1][:-1]
                        if last_tag in (" ", "+") and new_lines and new_lines[-1].endswith("\n"):
                            new_lines[-1] = new_lines[-1][:-1]
                    else:
                        raise PatchError(f"Unexpected diff line at {i + 1}: {hl!r}")
                    i += 1
                if len(old_lines) != old_count or len(new_lines) != new_count:
                    raise PatchError(
                        f"Hunk line count mismatch for {rel_path}: "
                        f"expected (-{old_count},+{new_count}), got (-{len(old_lines)},+{len(new_lines)})"
                    )
                hunks.append(Hunk(old_start, old_count, new_start, new_count, old_lines, new_lines))
            if not hunks:
                raise PatchError(f"No hunks found for {rel_path}")
            file_patches.append(FilePatch(rel_path, hunks))
        else:
            i += 1

    if not file_patches:
        raise PatchError("Patch file contains no file diffs")
    return file_patches


def _apply_hunks(source_lines, hunks, reverse: bool = False):
    out: list[str] = []
    cursor = 0
    for hunk in hunks:
        start = (hunk.new_start if reverse else hunk.old_start) - 1
        expected = hunk.new_lines if reverse else hunk.old_lines
        replacement = hunk.old_lines if reverse else hunk.new_lines
        if start < cursor or start + len(expected) > len(source_lines):
            return None
        if source_lines[start : start + len(expected)] != expected:
            return None
        out.extend(source_lines[cursor:start])
        out.extend(replacement)
        cursor = start + len(expected)
    out.extend(source_lines[cursor:])
    return out


def apply_patch(source_dir: Path, patch_path: Path = DEFAULT_PATCH, check_only: bool = False) -> dict:
    source_root = source_dir.resolve()
    if not source_root.is_dir():
        raise PatchError(f"Source directory does not exist: {source_root}")
    patch_file = patch_path.resolve()
    if not patch_file.is_file():
        raise PatchError(f"Patch file does not exist: {patch_file}")

    file_patches = parse_unified_diff(patch_file.read_text(encoding="utf-8"))
    pending_writes: list[tuple[Path, bytes]] = []
    applied: list[str] = []
    already_applied: list[str] = []

    for fp in file_patches:
        target = (source_root / fp.path).resolve()
        if not target.is_relative_to(source_root):
            raise PatchError(f"Target escapes source root: {fp.path}")
        if not target.is_file():
            raise PatchError(f"Expected upstream file not found: {fp.path}")

        raw_bytes = target.read_bytes()
        use_crlf = b"\r\n" in raw_bytes
        text_lf = raw_bytes.decode("utf-8").replace("\r\n", "\n")
        source_lines = text_lf.splitlines(keepends=True)

        patched_lines = _apply_hunks(source_lines, fp.hunks, reverse=False)
        if patched_lines is not None:
            patched_text = "".join(patched_lines)
            if use_crlf:
                patched_text = patched_text.replace("\n", "\r\n")
            pending_writes.append((target, patched_text.encode("utf-8")))
            applied.append(fp.path)
            continue

        reverted_lines = _apply_hunks(source_lines, fp.hunks, reverse=True)
        if reverted_lines is not None:
            already_applied.append(fp.path)
            continue

        raise PatchError(
            f"Patch mismatch for {fp.path}; ensure source matches pinned RVC-Boss/GPT-SoVITS e91506f1"
        )

    if not check_only:
        for target, data in pending_writes:
            target.write_bytes(data)

    return {
        "patch": patch_file.name,
        "files": len(file_patches),
        "applied": applied,
        "alreadyApplied": already_applied,
        "checkOnly": check_only,
    }


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Apply SovitsKit upstream patches to pinned GPT-SoVITS e91506f1.")
    parser.add_argument("source_dir", type=Path, help="Path to prepared GPT-SoVITS source directory")
    parser.add_argument("--patch", type=Path, default=DEFAULT_PATCH, help="Path to unified diff patch file")
    parser.add_argument("--check", action="store_true", help="Verify patch applicability without writing files")
    args = parser.parse_args(argv)
    try:
        result = apply_patch(args.source_dir, args.patch, check_only=args.check)
    except PatchError as exc:
        print(f"apply-upstream-patch error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
