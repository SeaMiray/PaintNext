"""Build and validate the final 3D Blend Painter Blender 5.3+ extension archive."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = WORKSPACE_ROOT / "src" / "blend_painter_3d"
DIST_DIR = WORKSPACE_ROOT / "dist"


def _blender_version(exe: Path) -> tuple[int, int] | None:
    try:
        res = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        m = re.search(r"Blender\s+(\d+)\.(\d+)", res.stdout or "")
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _dir_version_key(path: Path) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", path.name)]
    return tuple(nums) if nums else (0,)


def find_blender_exe(min_version: tuple[int, int] = (5, 3)) -> Path | None:
    """Resolve a Blender >= 5.3 binary via BLENDER_EXE, PATH, or standard install folders."""
    env_val = os.environ.get("BLENDER_EXE", "").strip()
    if env_val:
        p = Path(env_val)
        if p.is_file():
            ver = _blender_version(p)
            if ver is not None and ver >= min_version:
                return p

    candidates: list[Path] = []
    which_val = shutil.which("blender")
    if which_val:
        candidates.append(Path(which_val))

    if sys.platform == "win32":
        for prog_env in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(prog_env)
            if not base:
                continue
            bf_root = Path(base) / "Blender Foundation"
            if bf_root.is_dir():
                for child in sorted(bf_root.glob("Blender*"), key=_dir_version_key, reverse=True):
                    candidates.append(child / "blender.exe")
            candidates.append(Path(base) / "Steam" / "steamapps" / "common" / "Blender" / "blender.exe")
    elif sys.platform == "darwin":
        candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    else:
        candidates.extend([Path("/usr/bin/blender"), Path("/usr/local/bin/blender")])

    seen: set[Path] = set()
    for cand in candidates:
        if not cand.is_file() or cand in seen:
            continue
        seen.add(cand)
        ver = _blender_version(cand)
        if ver is not None and ver >= min_version:
            return cand
    return None


def main() -> int:
    blender_exe = find_blender_exe()
    if blender_exe is None:
        print(
            "ERROR: Blender 5.3+ executable not found. Set BLENDER_EXE or add blender to PATH.",
            file=sys.stderr,
        )
        return 1
    if not SRC_PKG.exists():
        print(f"ERROR: Source package missing at {SRC_PKG}", file=sys.stderr)
        return 1

    manifest_path = SRC_PKG / "blender_manifest.toml"
    try:
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        version_str = str(manifest.get("version", "1.0.0")).replace(".", "_")
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: Invalid blender_manifest.toml: {exc}", file=sys.stderr)
        return 1

    output_zip = DIST_DIR / f"3d_blend_painter_{version_str}.zip"
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_name(f".{output_zip.name}.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()

    try:
        cmd = [
            str(blender_exe),
            "--command",
            "extension",
            "build",
            "--source-dir",
            str(SRC_PKG),
            "--output-filepath",
            str(tmp_zip),
        ]
        res = subprocess.run(cmd, encoding="utf-8", errors="replace", capture_output=True)
        print(res.stdout)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
        if res.returncode != 0:
            return res.returncode

        if not tmp_zip.exists():
            print(f"ERROR: Expected archive not created at {tmp_zip}", file=sys.stderr)
            return 1

        # Audit zip contents: zero caches/commercial assets, only bp_*.png icons, LICENSE & manifest present
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            names = zf.namelist()
        bad = [
            n
            for n in names
            if (nl := n.lower())
            and (
                "__pycache__" in nl
                or nl.endswith((".pyc", ".pyo", ".blend", ".blend1", ".ds_store", "thumbs.db"))
                or nl.startswith("assets/thumbnails/")
                or (
                    nl.startswith("assets/icons/")
                    and not nl.endswith("/")
                    and not (Path(nl).name.startswith("bp_") and nl.endswith(".png"))
                )
            )
        ]
        if bad:
            print(f"ERROR: Unwanted build artifacts inside extension zip: {bad}", file=sys.stderr)
            return 1

        required = {
            "blender_manifest.toml",
            "LICENSE",
            "__init__.py",
            "assets/icons/bp_logo.png",
            "assets/icons/bp_repair_bevel.png",
        }
        missing = [r for r in required if r not in names]
        if missing:
            print(f"ERROR: Missing required files inside extension zip: {missing}", file=sys.stderr)
            return 1

        tmp_zip.replace(output_zip)
        size_mb = output_zip.stat().st_size / (1024 * 1024)
        print(f"Built extension package: {output_zip} ({size_mb:.2f} MB, {len(names)} entries)")
        return 0
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
