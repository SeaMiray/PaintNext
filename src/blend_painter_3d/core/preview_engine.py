"""Blender 5.3 EEVEE Fast <-> Cycles DLSS viewport preview switcher."""

from __future__ import annotations

import bpy

from .context_utils import find_area, get_addon_preferences, get_scene_props


def ensure_cycles_gpu(context: bpy.types.Context) -> str:
    """Enable best available GPU backend (OptiX -> CUDA) for Cycles without clobbering existing user prefs."""
    scene = context.scene
    cycles = scene.cycles
    prefs = context.preferences
    cycles_addon = prefs.addons.get("cycles")
    if cycles_addon is None:
        cycles.device = "CPU"
        return "CPU"

    cprefs = cycles_addon.preferences
    prev_type = cprefs.compute_device_type
    prev_use = [(d.type, d.name, bool(d.use)) for d in cprefs.devices]

    # Respect user's already-configured GPU backend & device checkboxes (multi-GPU / CPU+GPU).
    if prev_type in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            cprefs.refresh_devices()
        except (TypeError, ValueError, RuntimeError):
            pass
        if any(d.use and d.type == prev_type for d in cprefs.devices):
            cycles.device = "GPU"
            return prev_type

    # Probe GPU devices via refresh_devices (guarded for headless/no-GPU safety)
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            cprefs.compute_device_type = backend
            cprefs.refresh_devices()
        except (TypeError, ValueError, RuntimeError):
            continue
        gpu_devs = [d for d in cprefs.devices if d.type == backend]
        if gpu_devs:
            for d in cprefs.devices:
                d.use = d.type == backend
            cycles.device = "GPU"
            return backend

    # No GPU found: restore user's original Cycles compute preferences instead of leaving them mutated.
    try:
        cprefs.compute_device_type = prev_type
        cprefs.refresh_devices()
        prev_map = {(t, nm): use for t, nm, use in prev_use}
        for d in cprefs.devices:
            if (d.type, d.name) in prev_map:
                d.use = prev_map[(d.type, d.name)]
    except (TypeError, ValueError, RuntimeError):
        pass
    cycles.device = "CPU"
    return "CPU"


def _set_viewport_shading(context: bpy.types.Context, shading_type: str) -> None:
    space = getattr(context, "space_data", None)
    if space is not None and getattr(space, "type", "") == "VIEW_3D":
        space.shading.type = shading_type
        return
    area = find_area(context, "VIEW_3D")
    if area is not None:
        for sp in area.spaces:
            if sp.type == "VIEW_3D":
                sp.shading.type = shading_type
                break


def switch_preview_mode(context: bpy.types.Context, mode: str) -> dict[str, str]:
    """Switch active scene preview between EEVEE Fast and Cycles DLSS (Blender 5.3)."""
    scene = context.scene
    props = get_scene_props(context)
    prefs = get_addon_preferences(context)

    if mode == "EEVEE":
        scene.render.engine = "BLENDER_EEVEE"
        _set_viewport_shading(context, "MATERIAL")
        return {"engine": "BLENDER_EEVEE", "denoiser": "NONE", "device": "EEVEE"}

    scene.render.engine = "CYCLES"
    backend = ensure_cycles_gpu(context)
    cycles = scene.cycles

    samples = props.dlss_preview_samples if props else (prefs.dlss_preview_samples if prefs else 32)
    quality = props.dlss_upscale_quality if props else (prefs.dlss_default_quality if prefs else "BALANCED")
    start_sample = props.dlss_start_sample if props else 1

    cycles.preview_samples = samples
    cycles.use_preview_denoising = True
    if hasattr(cycles, "preview_denoising_start_sample"):
        cycles.preview_denoising_start_sample = start_sample
    if hasattr(cycles, "preview_denoising_input_passes"):
        try:
            cycles.preview_denoising_input_passes = "RGB_ALBEDO_NORMAL"
        except (TypeError, ValueError):
            pass
    if hasattr(cycles, "preview_denoising_use_gpu"):
        cycles.preview_denoising_use_gpu = cycles.device == "GPU"

    selected_denoiser = "AUTO"
    denoiser_candidates = (
        ("DLSS", "OPTIX", "OPENIMAGEDENOISE", "AUTO")
        if (cycles.device == "GPU" and backend == "OPTIX")
        else ("OPENIMAGEDENOISE", "AUTO")
    )
    for candidate in denoiser_candidates:
        try:
            cycles.preview_denoiser = candidate
            selected_denoiser = cycles.preview_denoiser
            break
        except (TypeError, ValueError):
            continue

    if hasattr(cycles, "preview_denoising_upscale_quality"):
        try:
            cycles.preview_denoising_upscale_quality = quality
        except (TypeError, ValueError):
            pass

    _set_viewport_shading(context, "RENDERED")
    return {
        "engine": "CYCLES",
        "device": cycles.device,
        "backend": backend,
        "denoiser": selected_denoiser,
        "upscale": getattr(cycles, "preview_denoising_upscale_quality", "NONE"),
    }
