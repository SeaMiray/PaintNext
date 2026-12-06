"""Master regression suite + isolated Extension Zip install verification for 3D Blend Painter."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = WORKSPACE_ROOT / "src" / "blend_painter_3d"

PHASE_TESTS = (
    "test_phase1_core.py",
    "test_phase1_5_ui.py",
    "test_phase2_eevee_dlss.py",
    "test_phase3_decals.py",
    "test_phase4_workflow.py",
    "test_phase5_baker.py",
    "test_phase6_library_presets.py",
    "test_phase7_masks_paint.py",
    "test_phase8_next_gen.py",
    "test_codex_improvements.py",
)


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


def _find_blender_exe(min_version: tuple[int, int] = (5, 3)) -> Path | None:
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


def _get_dist_zip() -> Path:
    manifest = tomllib.loads((SRC_PKG / "blender_manifest.toml").read_text(encoding="utf-8"))
    version_str = str(manifest.get("version", "1.0.0")).replace(".", "_")
    return WORKSPACE_ROOT / "dist" / f"3d_blend_painter_{version_str}.zip"


def _run_blender_script(blender_exe: Path, script_path: Path) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    res = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dt = time.perf_counter() - t0
    output = res.stdout + ("\n" + res.stderr if res.stderr else "")
    return (res.returncode == 0), dt, output


def _run_isolated_extension_install_test(blender_exe: Path, dist_zip: Path) -> tuple[bool, float, str]:
    """Install built extension zip into an isolated temp Blender user dir and run smoke tests."""
    if not dist_zip.exists():
        return False, 0.0, f"Extension zip missing: {dist_zip}"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ.copy()
        env["BLENDER_USER_RESOURCES"] = tmp

        # 1. Install and enable via official Blender 5.3 extension CLI
        install_res = subprocess.run(
            [
                str(blender_exe),
                "--background",
                "--command",
                "extension",
                "install-file",
                "-r",
                "user_default",
                "-e",
                str(dist_zip),
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if install_res.returncode != 0:
            dt = time.perf_counter() - t0
            return False, dt, f"Install failed:\n{install_res.stdout}\n{install_res.stderr}"

        # 2. Launch Blender WITHOUT --factory-startup so the installed extension auto-loads!
        smoke_code = r"""
import addon_utils, bpy, os, tempfile
from pathlib import Path

ext_mod = "bl_ext.user_default.blend_painter_3d"
loaded_default, loaded_state = addon_utils.check(ext_mod)
assert loaded_state, f"Extension {ext_mod} failed to enable on startup"

import importlib
mod = importlib.import_module(ext_mod)
from bl_ext.user_default.blend_painter_3d.core import bake_presets, connections, context_utils, library_loader, node_builders, preview_engine, previews, user_materials

prefs = context_utils.get_addon_preferences()
assert prefs is not None, f"get_addon_preferences() returned None under {ext_mod}"

# Test favorite persistence under real extension AddonPreferences
assert previews.toggle_favorite_node("BP Grunge", prefs) is True
assert "BP Grunge" in prefs.favorites_csv
assert previews.toggle_favorite_node("BP Grunge", prefs) is False

# Bug #45: Real AddonPreferences defaults apply to new scenes without overwriting edited scenes
prefs.default_bake_output_dir = "//ReviewMaps"
prefs.default_bake_format = "OPEN_EXR"
prefs.dlss_preview_samples = 19
prefs.dlss_default_quality = "QUALITY"

bpy.context.scene.bp_props.bake_output_dir = "//CustomEdited"
bpy.context.scene.bp_props.dlss_preview_samples = 42

new_sc = bpy.data.scenes.new("ExtPrefNewScene")
assert new_sc.bp_props.bake_output_dir == "//ReviewMaps", f"Got {new_sc.bp_props.bake_output_dir}"
assert new_sc.bp_props.bake_image_format == "OPEN_EXR", f"Got {new_sc.bp_props.bake_image_format}"
assert new_sc.bp_props.dlss_preview_samples == 19, f"Got {new_sc.bp_props.dlss_preview_samples}"
assert new_sc.bp_props.dlss_upscale_quality == "QUALITY", f"Got {new_sc.bp_props.dlss_upscale_quality}"
with bpy.context.temp_override(scene=new_sc):
    preview_engine.switch_preview_mode(bpy.context, "CYCLES_DLSS")
assert new_sc.cycles.preview_samples == 19
assert bpy.context.scene.bp_props.bake_output_dir == "//CustomEdited"
assert bpy.context.scene.bp_props.dlss_preview_samples == 42
bpy.data.scenes.remove(new_sc)

# Test loading built-in clean-room nodes & building core nodes
mat = bpy.data.materials.new("ExtInstallMat")
nt = context_utils.ensure_material_node_tree(mat)
l_node = node_builders.instantiate_core_node(nt, "BP_LAYER")
m_node = node_builders.instantiate_core_node(nt, "BP_DYNAMIC_MIXER")
g_node = library_loader.append_node_group("BP Grunge", nt)
e_node = library_loader.append_node_group("Edges", nt)
assert l_node is not None and m_node is not None and g_node is not None and e_node is not None

# Test optional external .blend library discovery & loading
with tempfile.TemporaryDirectory() as ext_td:
    ext_dir = Path(ext_td)
    ext_grp = bpy.data.node_groups.new("ExtCustomNoise", "ShaderNodeTree")
    ext_grp.interface.new_socket("Value", in_out="OUTPUT", socket_type="NodeSocketFloat")
    ext_val = ext_grp.nodes.new("ShaderNodeValue")
    ext_val.outputs[0].default_value = 0.77
    ext_gout = ext_grp.nodes.new("NodeGroupOutput")
    ext_grp.links.new(ext_val.outputs[0], ext_gout.inputs["Value"])
    bpy.data.libraries.write(str(ext_dir / "custom_pack.blend"), {ext_grp}, fake_user=True)
    bpy.data.node_groups.remove(ext_grp, do_unlink=True)

    prefs.node_library_dir = str(ext_dir)
    previews.scan_thumbnail_index(force=True)
    ext_loaded = library_loader.append_node_group("ExtCustomNoise", nt)
    assert ext_loaded is not None and "Value" in ext_loaded.outputs
    prefs.node_library_dir = ""

# Test User Material Library path under isolated extension + Game Engine preset detection
ext_lib_dir = user_materials.get_user_materials_dir(create=True)
assert os.environ["BLENDER_USER_RESOURCES"].lower() in str(ext_lib_dir).lower(), f"User mat dir outside temp env: {ext_lib_dir}"
l_node.inputs["Alpha"].default_value = 0.6
bsdf_ex = context_utils.get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")
connections.connect_to_bsdf(nt, l_node, bsdf_ex)
saved_entry = user_materials.save_user_material(mat, "ExtUserMat", category="GENERAL", render_thumbnail=True)
assert saved_entry.has_alpha is True and saved_entry.thumb_path.exists()
loaded_um = user_materials.load_user_material(saved_entry.slug, bpy.context, mode="APPEND")
assert loaded_um is not None
assert user_materials.delete_user_material(saved_entry.slug) is True

bpy.ops.mesh.primitive_plane_add()
bpy.context.active_object.data.materials.append(mat)
ok_p, _sum_p, feats_p = bake_presets.apply_game_engine_preset(bpy.context, "UNITY_HDRP")
assert ok_p and feats_p.has_alpha and bpy.context.scene.bp_props.bake_alpha_channel == "smoothness"
assert bpy.context.scene.bp_props.bake_pack_alpha_in_color is True

# Test clean disable
addon_utils.disable(ext_mod, default_set=True)
_, state_after = addon_utils.check(ext_mod)
assert not state_after, "Extension remained active after disable"
print("[PASS] Isolated Extension zip install -> startup -> prefs -> core & external nodes -> disable verified!")
"""
        smoke_res = subprocess.run(
            [
                str(blender_exe),
                "--background",
                "--python-exit-code",
                "1",
                "--python-expr",
                smoke_code,
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        dt = time.perf_counter() - t0
        combined = install_res.stdout + "\n" + smoke_res.stdout + ("\n" + smoke_res.stderr if smoke_res.stderr else "")
        return (smoke_res.returncode == 0), dt, combined


def main() -> int:
    blender_exe = _find_blender_exe()
    if blender_exe is None:
        print(
            "ERROR: Blender 5.3+ executable not found. Set BLENDER_EXE or add blender to PATH.",
            file=sys.stderr,
        )
        return 1

    dist_zip = _get_dist_zip()
    tests_dir = Path(__file__).resolve().parent
    results: list[tuple[str, bool, float]] = []
    all_ok = True

    for name in PHASE_TESTS:
        path = tests_dir / name
        print(f"\n>>> Running {name} ...")
        ok, dt, out = _run_blender_script(blender_exe, path)
        results.append((name, ok, dt))
        for line in out.splitlines():
            if line.startswith(("[PASS]", "[BENCHMARK]", "AssertionError", "Traceback", "Error:")):
                print("   ", line)
        if not ok:
            all_ok = False
            print(f"--- FULL FAILURE OUTPUT ({name}) ---\n{out}")

    print("\n>>> Running Isolated Extension Zip Install & Startup Smoke Test ...")
    ext_ok, ext_dt, ext_out = _run_isolated_extension_install_test(blender_exe, dist_zip)
    results.append(("isolated_extension_install", ext_ok, ext_dt))
    for line in ext_out.splitlines():
        if line.startswith(("[PASS]", "AssertionError", "Traceback", "Error:")):
            print("   ", line)
    if not ext_ok:
        all_ok = False
        print(f"--- FULL FAILURE OUTPUT (isolated_extension_install) ---\n{ext_out}")

    print("\n" + "=" * 68)
    print("3D Blend Painter - Master Test Summary")
    print("=" * 68)
    for name, ok, dt in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:30s} ({dt:5.2f}s)")
    print("=" * 68)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
