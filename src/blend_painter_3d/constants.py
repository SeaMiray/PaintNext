"""Static constants, mappings, and library metadata for 3D Blend Painter."""

from __future__ import annotations

ADDON_NAME = "3D Blend Painter"
DEFAULT_DECAL_COLLECTION = "BP_Decals"

# Ordered categories: (id, display_label, icon_name, default_enabled)
LIBRARY_CATEGORIES: tuple[tuple[str, str, str, bool], ...] = (
    ("grunges", "Grunges", "TEXTURE", True),
    ("imperfections", "Imperfections", "BRUSH_DATA", True),
    ("normals", "Normals", "ORIENTATION_NORMAL", True),
    ("metal", "Metal", "SHADING_RENDERED", True),
    ("fabric", "Fabric", "SURFACE_DATA", True),
    ("wood", "Wood", "MESH_CUBE", True),
    ("patterns", "Patterns", "GRID", True),
    ("manmade", "Man Made", "MOD_BUILD", True),
    ("liquid", "Liquid", "MOD_FLUIDSIM", True),
    ("decals", "Decals", "IMAGE_DATA", True),
    ("shaders", "Shaders", "NODE_MATERIAL", True),
    ("environment", "Environment", "WORLD", False),
    ("space", "Space", "LIGHT_SUN", False),
    ("city", "City", "HOME", False),
    ("screen", "Screen", "DESKTOP", False),
)

# Name-based socket map: BP Layer / BP Mix Layers output name -> Principled BSDF input name (Blender 5.3+)
BSDF_SOCKET_MAP: dict[str, str] = {
    "Color": "Base Color",
    "Metallic": "Metallic",
    "Roughness": "Roughness",
    "IOR": "IOR",
    "Alpha": "Alpha",
    "Thin Wall": "Thin Wall",
    "Normal": "Normal",
    "SSS Weight": "Subsurface Weight",
    "SSS Scale": "Subsurface Scale",
    "Transmission": "Transmission Weight",
    "Dispersion Scale": "Transmission Dispersion Scale",
    "Dispersion Abbe": "Transmission Dispersion Abbe Number",
    "Coat Weight": "Coat Weight",
    "Coat Roughness": "Coat Roughness",
    "Coat IOR": "Coat IOR",
    "Coat Tint": "Coat Tint",
    "Coat Normal": "Coat Normal",
    "Sheen Weight": "Sheen Weight",
    "Sheen Roughness": "Sheen Roughness",
    "Sheen Tint": "Sheen Tint",
    "Emission Color": "Emission Color",
    "Emission Strength": "Emission Strength",
    "Thin Film Thickness": "Thin Film Thickness",
    "Thin Film IOR": "Thin Film IOR",
}

CORE_PBR_CHANNELS: tuple[str, ...] = (
    "Color",
    "Metallic",
    "Roughness",
    "IOR",
    "Alpha",
    "Normal",
    "Emission Color",
    "Emission Strength",
)

EXTENDED_PBR_CHANNELS: tuple[str, ...] = (
    "Thin Wall",
    "SSS Weight",
    "SSS Scale",
    "Transmission",
    "Dispersion Scale",
    "Dispersion Abbe",
    "Coat Weight",
    "Coat Roughness",
    "Coat IOR",
    "Coat Tint",
    "Coat Normal",
    "Sheen Weight",
    "Sheen Roughness",
    "Sheen Tint",
    "Thin Film Thickness",
    "Thin Film IOR",
    "Height",
)

MASKS_LIST: tuple[tuple[str, str, str], ...] = (
    ("NONE", "None", "No favorite mask"),
    ("EDGES", "Edges", "Edges mask (AO)"),
    ("CAVITY", "Cavity", "Cavity mask (AO)"),
    ("ALL_EDGES", "All Edges", "All Edges mask (Bevel)"),
    ("PLANE_BORDERS", "Plane Borders", "Plane Borders mask"),
    ("N_EDGE", "N Edge", "Normal Edge mask"),
    ("CURVATURE", "Curvature (EEVEE)", "Fast EEVEE-compatible geometry curvature mask"),
    ("SLOPE", "Slope", "Slope mask"),
    ("ALTITUDE", "Altitude", "Altitude mask"),
    ("STREAKS", "Streaks", "Geometry streaks mask"),
    ("DIRECTIONAL", "Directional", "Directional mask"),
    ("LOCAL", "Local", "Local 3D mask"),
    ("COLOR", "Color Attribute", "Color attribute mask"),
    ("PAINT", "Paint", "Painted image mask"),
    ("ID_MAP", "ID Color Mask", "Per-object ID image color mask"),
    ("WEAR_DIRT", "Wear & Dirt", "Curvature + baked short AO + grunge wear & proximity dirt mask"),
)

FRAME_PRESETS: dict[str, tuple[str, tuple[float, float, float]]] = {
    "COLOR": ("Color", (0.20, 0.36, 0.52)),
    "DECAL": ("Decals", (0.48, 0.28, 0.16)),
    "ROUGHNESS": ("Roughness", (0.26, 0.42, 0.32)),
    "NORMAL": ("Normal", (0.34, 0.24, 0.48)),
    "MASK": ("Masks", (0.45, 0.40, 0.18)),
}

COLOR_RAMP_DEFAULT_NAME = "BP Mask Adjust"

RESOLUTION_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("256", "256", "256 px"),
    ("512", "512", "512 px"),
    ("1024", "1024", "1024 px"),
    ("2048", "2048", "2048 px"),
    ("4096", "4096", "4096 px"),
    ("8192", "8192", "8192 px"),
)
