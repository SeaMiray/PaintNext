"""Procedural grunge masks with matched roughness and bump outputs."""

from typing import Callable

import bpy

from .node_builders import _add_socket
from .preset_nodes import (
    combine, connect, float_sockets, layout, luminance, map_range, math_node,
    mix, new_preset, noise, rotate, separate, vector_math, voronoi, warp,
)


def _dirt(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    macro = noise(tree, vector, seed, scale, 6.0, 0.6)["Fac"]
    mid = noise(tree, vector, math_node(tree, "ADD", seed, 2.1),
                math_node(tree, "MULTIPLY", scale, 2.0), inputs["Detail"], 0.65)["Fac"]
    grain = noise(tree, vector, math_node(tree, "ADD", seed, 7.3),
                  math_node(tree, "MULTIPLY", scale, 4.5), 8.0, 0.72)["Fac"]
    edge = math_node(tree, "MULTIPLY_ADD", inputs["Dirt Spread"], -0.42, 0.68)
    body = math_node(tree, "MULTIPLY_ADD", mid, 0.33, macro)
    body = math_node(tree, "SUBTRACT", body, edge)
    mud = map_range(tree, body, 0.04, 0.42, smooth=True)
    stipple = map_range(tree, grain, 0.34, 0.72)
    return mix(tree, "FLOAT", inputs["Grain"], mud, math_node(tree, "MULTIPLY", mud, stipple))


def _rust(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    bent = warp(tree, vector, seed, math_node(tree, "MULTIPLY", scale, 0.8), inputs["Distortion"])
    ridges = noise(tree, bent, math_node(tree, "ADD", seed, 3.4), scale, 5.0, 0.62,
                   kind="RIDGED_MULTIFRACTAL")["Fac"]
    pits = voronoi(tree, bent, math_node(tree, "ADD", seed, 11.8),
                   math_node(tree, "MULTIPLY", scale, 2.7))["Distance"]
    stain = math_node(tree, "MULTIPLY_ADD", inputs["Spread"], -0.8, 0.85)
    bloom = map_range(tree, math_node(tree, "SUBTRACT", ridges, stain), 0.02, 0.63, smooth=True)
    core = map_range(tree, pits, 0.2, 0.72, 1.0, 0.0, smooth=True)
    return math_node(tree, "MULTIPLY_ADD", core, inputs["Pitting"], bloom, clamp=True)


def _scratches(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    inverse = math_node(tree, "DIVIDE", 1.0, math_node(tree, "MAXIMUM", inputs["Length"], 1.0))
    stretch = combine(tree, inverse, 1.0, 1.0)
    outer = math_node(tree, "ADD", inputs["Width"], 0.14)
    lines = []
    for angle, layer_seed in (
        (inputs["Rotation"], seed),
        (math_node(tree, "ADD", inputs["Rotation"], 1.0472), math_node(tree, "ADD", seed, 13.6)),
    ):
        stretched = vector_math(tree, "MULTIPLY", rotate(tree, vector, angle), stretch)
        cells = voronoi(tree, stretched, layer_seed, scale)
        streak = map_range(tree, cells["Distance"], inputs["Width"], outer, 1.0, 0.0, smooth=True)
        gate = math_node(tree, "LESS_THAN", luminance(tree, cells["Color"]), inputs["Density"])
        lines.append(math_node(tree, "MULTIPLY", streak, gate))
    return math_node(tree, "MAXIMUM", *lines)


def _water_stains(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    bent = warp(tree, vector, seed, scale, inputs["Distortion"])
    rings = voronoi(tree, bent, math_node(tree, "ADD", seed, 2.3), scale,
                    feature="SMOOTH_F1")["Distance"]
    deviation = math_node(tree, "ABSOLUTE", math_node(tree, "SUBTRACT", rings, 0.64))
    width = math_node(tree, "MAXIMUM", inputs["Ring Width"], 0.0001)
    ring = map_range(tree, deviation, 0.0, width, 1.0, 0.0)
    flecks = noise(tree, vector, math_node(tree, "ADD", seed, 21.7),
                  math_node(tree, "MULTIPLY", scale, 8.0), 3.0, 0.68)["Fac"]
    broken = map_range(tree, flecks, 0.35, 0.63, smooth=True)
    return math_node(tree, "MULTIPLY", ring, mix(tree, "FLOAT", inputs["Breakup"], 1.0, broken))


def _leaks(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    squeeze = math_node(tree, "DIVIDE", 1.0, math_node(tree, "MAXIMUM", inputs["Vertical Stretch"], 0.2))
    stretched = vector_math(tree, "MULTIPLY", vector, combine(tree, 1.0, 1.0, squeeze))
    stains = noise(tree, stretched, seed, scale, inputs["Detail"], 0.64)["Fac"]
    rivulets = noise(tree, stretched, math_node(tree, "ADD", seed, 9.4),
                     math_node(tree, "MULTIPLY", scale, 3.1), 3.0, 0.57)["Fac"]
    tracks = math_node(tree, "MULTIPLY_ADD", rivulets, 0.34, stains)
    cutoff = math_node(tree, "MULTIPLY_ADD", inputs["Density"], -0.5, 0.83)
    return map_range(tree, math_node(tree, "SUBTRACT", tracks, cutoff), 0.0, 0.38, smooth=True)


def _smudges(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    bent = warp(tree, vector, seed, math_node(tree, "MULTIPLY", scale, 0.35), inputs["Distortion"])
    bands = vector_math(tree, "MULTIPLY", bent, (0.35, 1.65, 0.65))
    soft = noise(tree, bands, math_node(tree, "ADD", seed, 3.5), scale, inputs["Detail"], 0.55)["Fac"]
    smear = noise(tree, bent, math_node(tree, "ADD", seed, 11.9),
                  math_node(tree, "MULTIPLY", scale, 2.3), 2.0, 0.48)["Fac"]
    blend = math_node(tree, "MULTIPLY_ADD", soft,
                      math_node(tree, "MULTIPLY_ADD", smear, 0.95, 0.46), 0.0)
    lower = math_node(tree, "MULTIPLY_ADD", inputs["Smudge Softness"], -0.16, 0.42)
    upper = math_node(tree, "MULTIPLY_ADD", inputs["Smudge Softness"], 0.26, 0.54)
    return map_range(tree, blend, lower, upper, smooth=True)


def _chipping(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    bent = warp(tree, vector, seed, math_node(tree, "MULTIPLY", scale, 6.5), inputs["Distortion"])
    flakes = noise(tree, bent, math_node(tree, "ADD", seed, 18.1), scale, 5.0, 0.68)["Fac"]
    edge = math_node(tree, "MULTIPLY_ADD", inputs["Coverage"], -0.4, 0.7)
    softness = math_node(tree, "MULTIPLY_ADD", inputs["Edge Crispness"], -0.19, 0.2)
    return map_range(tree, flakes, edge, math_node(tree, "ADD", edge, softness), smooth=True)


def _dust(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    beds = noise(tree, vector, seed, scale, inputs["Detail"], 0.65)["Fac"]
    fines = noise(tree, vector, math_node(tree, "ADD", seed, 14.2),
                  math_node(tree, "MULTIPLY", scale, 8.0), 3.0, 0.76)["Fac"]
    width = math_node(tree, "MULTIPLY_ADD", inputs["Dust Softness"], 0.27, 0.47)
    deposits = map_range(tree, beds, 0.27, width, smooth=True)
    powder = math_node(tree, "MULTIPLY_ADD", fines, 1.2, 0.15)
    dusty = math_node(tree, "MULTIPLY_ADD", deposits, powder,
                      math_node(tree, "MULTIPLY", fines, 0.12), clamp=True)
    return mix(tree, "FLOAT", inputs["Fine Dust"], deposits, dusty)


def _splatter(tree, vector, inputs):
    seed, scale = inputs["Seed"], inputs["Scale"]
    bent = warp(tree, vector, seed, scale, inputs["Distortion"])
    drops = []
    for frequency, offset, fade in ((1.0, 4.1, 0.12), (3.7, 20.3, 0.08)):
        cells = voronoi(tree, bent, math_node(tree, "ADD", seed, offset),
                        math_node(tree, "MULTIPLY", scale, frequency))
        size = inputs["Drop Size"]
        falloff = map_range(tree, cells["Distance"], size, math_node(tree, "ADD", size, fade),
                            1.0, 0.0, smooth=True)
        selected = math_node(tree, "LESS_THAN", luminance(tree, cells["Color"]), inputs["Density"])
        drops.append(math_node(tree, "MULTIPLY", falloff, selected))
    return math_node(tree, "MAXIMUM", *drops)


_PRESETS = {
    "Grunge Dirt": (_dirt, 5.0, ("dirt", "mud", "泥", "汚れ"),
                    (("Dirt Spread", 0.55, 0, 1), ("Detail", 5, 0, 15), ("Grain", 0.45, 0, 1))),
    "Grunge Rust": (_rust, 4.5, ("rust", "corrosion", "錆", "腐食"),
                    (("Spread", 0.62, 0, 1), ("Pitting", 0.55, 0, 1), ("Distortion", 0.25, 0, 2))),
    "Grunge Scratches": (_scratches, 9.0, ("scratches", "abrasion", "擦り傷", "傷"),
                         (("Length", 4.5, 1, 24), ("Width", 0.47, 0.05, 0.8),
                          ("Density", 0.67, 0, 1), ("Rotation", 0.0, -6.2832, 6.2832))),
    "Grunge Water Stains": (_water_stains, 5.0, ("water", "stain", "水垢", "輪ジミ"),
                            (("Ring Width", 0.12, 0.001, 0.5), ("Breakup", 0.48, 0, 1),
                             ("Distortion", 0.16, 0, 2))),
    "Grunge Leaks": (_leaks, 8.0, ("leak", "drips", "垂れ", "雨だれ"),
                     (("Vertical Stretch", 5.5, 0.2, 30), ("Density", 0.58, 0, 1), ("Detail", 4, 0, 15))),
    "Grunge Smudges": (_smudges, 3.8, ("smudge", "wipe", "皮脂", "拭きムラ"),
                       (("Smudge Softness", 0.55, 0, 1), ("Distortion", 0.4, 0, 2), ("Detail", 3, 0, 15))),
    "Grunge Chipping": (_chipping, 5.5, ("chipping", "flakes", "塗装", "剥がれ"),
                        (("Coverage", 0.56, 0, 1), ("Edge Crispness", 0.72, 0, 1),
                         ("Distortion", 0.15, 0, 2))),
    "Grunge Dust": (_dust, 3.7, ("dust", "powder", "埃", "粉"),
                    (("Dust Softness", 0.65, 0, 1), ("Fine Dust", 0.7, 0, 1), ("Detail", 4, 0, 15))),
    "Grunge Splatter": (_splatter, 5.5, ("splatter", "drops", "飛沫", "跳ね汚れ"),
                        (("Drop Size", 0.44, 0.01, 0.85), ("Density", 0.68, 0, 1),
                         ("Distortion", 0.14, 0, 2))),
}


def _builder(name, formula, scale, controls):
    def build():
        tree, inputs, outputs, vector = new_preset(name, "bp_is_grunge_preset", "Object")
        for socket in ("Result", "Roughness"):
            _add_socket(tree, socket, "OUTPUT", "NodeSocketFloat", min_val=0.0, max_val=1.0)
        _add_socket(tree, "Normal", "OUTPUT", "NodeSocketVector")
        float_sockets(tree, (("Seed", 0.0, -1000, 1000), ("Scale", scale, 0.01, 500),
                             *controls, ("Contrast", 1.25, 0, 10), ("Roughness Min", 0.2, 0, 1),
                             ("Roughness Max", 0.85, 0, 1), ("Normal Strength", 0.2, 0, 5)))
        raw = formula(tree, vector, inputs)
        bias = math_node(tree, "MULTIPLY_ADD", inputs["Contrast"], -0.5, 0.5)
        result = math_node(tree, "MULTIPLY_ADD", raw, inputs["Contrast"], bias, clamp=True)
        connect(tree, result, outputs["Result"])
        connect(tree, map_range(tree, result, 0.0, 1.0, inputs["Roughness Min"],
                                inputs["Roughness Max"]), outputs["Roughness"])
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.24
        connect(tree, inputs["Normal Strength"], bump.inputs["Strength"])
        connect(tree, result, bump.inputs["Height"])
        connect(tree, bump.outputs["Normal"], outputs["Normal"])
        layout(tree)
        return tree
    return build


GRUNGE_PRESETS_SPECS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    name: ("grunges", "bp_masks", ("grunge", "グランジ", *tags))
    for name, (_formula, _scale, tags, _controls) in _PRESETS.items()
}
GRUNGE_PRESETS_BUILDERS: dict[str, Callable[[], bpy.types.ShaderNodeTree]] = {
    name: _builder(name, formula, scale, controls)
    for name, (formula, scale, _tags, controls) in _PRESETS.items()
}
