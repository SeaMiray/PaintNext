"""Tileable and procedural pattern presets with mask, relief and color outputs."""

import math
from typing import Callable

import bpy

from .node_builders import _add_socket
from .preset_nodes import (
    combine, connect, float_sockets, layout, luminance, map_range, math_node,
    mix, new_preset, noise, rotate, separate, vector_math, voronoi, warp,
)


def _scaled(tree, vector, scale, angle=None):
    if angle is not None:
        vector = rotate(tree, vector, angle)
    # Component scaling with a uniform vector socket preserves negative UVs.
    return vector_math(tree, "MULTIPLY", vector, scale)


def _phase(tree, coordinate):
    return math_node(tree, "FRACT", coordinate)


def _odd(tree, index):
    half = math_node(tree, "MULTIPLY", index, 0.5)
    return math_node(tree, "FLOOR", math_node(tree, "MULTIPLY", _phase(tree, half), 2.0))


def _soft_edge(tree, distance, edge, softness, *, descending=False):
    width = math_node(tree, "MAXIMUM", softness, 0.0001)
    upper = math_node(tree, "ADD", edge, width)
    return map_range(tree, distance, edge, upper, 1.0 if descending else 0.0,
                     0.0 if descending else 1.0, smooth=True)


def _stripe(tree, coordinate, duty, softness):
    radial = math_node(tree, "ABSOLUTE", math_node(tree, "SUBTRACT", _phase(tree, coordinate), 0.5))
    edge = math_node(tree, "MULTIPLY", duty, 0.5)
    soft = math_node(tree, "MINIMUM", softness, edge)
    start = math_node(tree, "SUBTRACT", edge, soft)
    return _soft_edge(tree, radial, start, soft, descending=True)


def _checker(tree, vector, inputs):
    x, y, _ = separate(tree, _scaled(tree, vector, inputs["Scale"], inputs["Rotation"]))
    y = math_node(tree, "MULTIPLY", y, inputs["Aspect"])
    waves = []
    for axis in (x, y):
        phase = _phase(tree, math_node(tree, "MULTIPLY_ADD", axis, 0.5, 0.25))
        triangle = math_node(tree, "ABSOLUTE", math_node(tree, "MULTIPLY_ADD", phase, 2.0, -1.0))
        waves.append(math_node(tree, "SUBTRACT", triangle, 0.5))
    check = math_node(tree, "MULTIPLY", *waves)
    width = math_node(tree, "MULTIPLY_ADD", inputs["Softness"], 0.18, 0.0001)
    mask = map_range(tree, check, math_node(tree, "MULTIPLY", width, -1.0), width, smooth=True)
    return mask, mask


def _hazard(tree, vector, inputs):
    x, _, _ = separate(tree, _scaled(tree, vector, inputs["Scale"], inputs["Angle"]))
    mask = _stripe(tree, x, inputs["Duty Cycle"], inputs["Softness"])
    return mask, mask


def _dots(tree, vector, inputs):
    x, y, _ = separate(tree, _scaled(tree, vector, inputs["Scale"]))
    odd = _odd(tree, math_node(tree, "FLOOR", y))
    offset = math_node(tree, "MULTIPLY", inputs["Stagger"], 0.5)
    x = math_node(tree, "MULTIPLY_ADD", odd, offset, x)
    position = combine(tree, _phase(tree, x), _phase(tree, y))
    delta = vector_math(tree, "SUBTRACT", position, (0.5, 0.5, 0.0))
    distance = vector_math(tree, "LENGTH", delta)
    mask = _soft_edge(tree, distance, inputs["Radius"], inputs["Softness"], descending=True)
    height = math_node(tree, "MULTIPLY", mask, map_range(tree, distance, 0.0, 0.50, 1.0, 0.45))
    return mask, height


def _brick(tree, vector, inputs):
    x, y, z = separate(tree, _scaled(tree, vector, inputs["Scale"]))
    row_height = math_node(tree, "MAXIMUM", inputs["Row Height"], 0.0001)
    row = math_node(tree, "FLOOR", math_node(tree, "DIVIDE", y, row_height))
    offset = math_node(tree, "MULTIPLY", inputs["Offset"], 0.5)
    x = math_node(tree, "MULTIPLY_ADD", _odd(tree, row), offset, x)
    coords = combine(tree, x, y, z)
    brick = tree.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.squash = 1.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 0.5
    for name, source in (("Vector", coords), ("Row Height", row_height),
                         ("Mortar Size", inputs["Mortar Width"]), ("Mortar Smooth", inputs["Mortar Smooth"])):
        connect(tree, source, brick.inputs[name])
    mask = math_node(tree, "SUBTRACT", 1.0, brick.outputs["Fac"], clamp=True)
    height = map_range(tree, mask, 0.0, 1.0, smooth=True)
    return mask, height


def _herringbone(tree, vector, inputs):
    x, y, _ = separate(tree, _scaled(tree, vector, inputs["Scale"], inputs["Rotation"]))
    ratio = math_node(tree, "MAXIMUM", math_node(tree, "ROUND", inputs["Block Ratio"]), 2.0)
    period = math_node(tree, "MULTIPLY", ratio, 2.0)
    ix, iy = math_node(tree, "FLOOR", x), math_node(tree, "FLOOR", y)
    index = math_node(tree, "ADD", ix, iy)
    phase = math_node(tree, "MULTIPLY", period, _phase(tree, math_node(tree, "DIVIDE", index, period)))
    fx, fy = _phase(tree, x), _phase(tree, y)
    is_horizontal = math_node(tree, "LESS_THAN", phase, ratio)
    along = math_node(tree, "ADD", phase, mix(tree, "FLOAT", is_horizontal,
                                             math_node(tree, "SUBTRACT", fy, ratio), fx))
    across = mix(tree, "FLOAT", is_horizontal, fx, fy)
    end = math_node(tree, "MINIMUM", along, math_node(tree, "SUBTRACT", ratio, along))
    side = math_node(tree, "MINIMUM", across, math_node(tree, "SUBTRACT", 1.0, across))
    border = math_node(tree, "MINIMUM", end, side)
    mask = _soft_edge(tree, border, inputs["Groove Width"], 0.018)
    height = _soft_edge(tree, border, inputs["Groove Width"], inputs["Bevel"])
    return mask, height


def _camo(tree, vector, inputs):
    scale, seed = inputs["Scale"], inputs["Seed"]
    bent = warp(tree, vector, seed, math_node(tree, "MULTIPLY", scale, 0.75), inputs["Distortion"])
    patches = noise(tree, bent, math_node(tree, "ADD", seed, 6.2), scale, 3.0, 0.68)["Fac"]
    portions = noise(tree, bent, math_node(tree, "ADD", seed, 15.4),
                     math_node(tree, "MULTIPLY", scale, 2.1), 2.0, 0.56)["Fac"]
    patches = math_node(tree, "MULTIPLY_ADD", portions, 0.34, patches)
    lower = math_node(tree, "MULTIPLY_ADD", inputs["Pattern Balance"], -0.30, 0.69)
    upper = math_node(tree, "ADD", lower, 0.19)
    width = math_node(tree, "MULTIPLY_ADD", inputs["Sharpness"], -0.095, 0.10)
    middle = _soft_edge(tree, patches, lower, width)
    inlay = _soft_edge(tree, patches, upper, width)
    mask = math_node(tree, "MULTIPLY", math_node(tree, "ADD", middle, inlay), 0.5)
    return mask, mask


def _circuit(tree, vector, inputs):
    x, y, _ = separate(tree, _scaled(tree, vector, inputs["Scale"]))
    fx = math_node(tree, "SUBTRACT", _phase(tree, x), 0.5)
    fy = math_node(tree, "SUBTRACT", _phase(tree, y), 0.5)
    quantized = combine(tree, math_node(tree, "FLOOR", x), math_node(tree, "FLOOR", y))
    cells = voronoi(tree, quantized, inputs["Seed"], 0.73, distance="MANHATTAN")
    choice = luminance(tree, cells["Color"])
    ax, ay = math_node(tree, "ABSOLUTE", fx), math_node(tree, "ABSOLUTE", fy)
    x_track = _soft_edge(tree, ay, inputs["Trace Width"], 0.02, descending=True)
    y_track = _soft_edge(tree, ax, inputs["Trace Width"], 0.02, descending=True)
    horizontal = math_node(tree, "LESS_THAN", choice, 0.59)
    vertical = math_node(tree, "GREATER_THAN", choice, 0.41)
    route = math_node(tree, "MAXIMUM", math_node(tree, "MULTIPLY", x_track, horizontal),
                      math_node(tree, "MULTIPLY", y_track, vertical))
    radius = vector_math(tree, "LENGTH", combine(tree, fx, fy))
    pad = _soft_edge(tree, radius, inputs["Pad Size"], 0.025, descending=True)
    mask = math_node(tree, "MAXIMUM", route, pad)
    height = math_node(tree, "MAXIMUM", math_node(tree, "MULTIPLY", route, 0.62), pad)
    return mask, height


def _mosaic(tree, vector, inputs):
    cells = voronoi(tree, vector, inputs["Seed"], inputs["Scale"], feature="DISTANCE_TO_EDGE",
                    randomness=inputs["Randomness"])
    groove = inputs["Groove Width"]
    return (_soft_edge(tree, cells["Distance"], groove, 0.016),
            _soft_edge(tree, cells["Distance"], groove, inputs["Bevel"]))


def _radial(tree, vector, inputs):
    x, y, _ = separate(tree, vector)
    x = math_node(tree, "SUBTRACT", x, inputs["Center X"])
    y = math_node(tree, "SUBTRACT", y, inputs["Center Y"])
    angle = math_node(tree, "ARCTAN2", y, x)
    phase = math_node(tree, "MULTIPLY_ADD", angle, 1.0 / math.tau, 0.5)
    sectors = math_node(tree, "MULTIPLY", phase, math_node(tree, "ROUND", inputs["Segments"]))
    angular = _stripe(tree, sectors, inputs["Duty Cycle"], inputs["Softness"])
    radius = vector_math(tree, "LENGTH", combine(tree, x, y))
    phase = _phase(tree, math_node(tree, "MULTIPLY", radius, inputs["Scale"]))
    triangle = math_node(tree, "ABSOLUTE", math_node(tree, "MULTIPLY_ADD", phase, 2.0, -1.0))
    rings = map_range(tree, triangle, 0.12, 0.90, 1.0, 0.52, smooth=True)
    mask = math_node(tree, "MULTIPLY", angular, rings)
    return mask, mask


_ANGLE = ("Rotation", 0.0, -math.tau, math.tau)
_SOFTNESS = ("Softness", 0.05, 0.0, 0.45)
_DUTY = ("Duty Cycle", 0.5, 0.02, 0.98)
_SEED = ("Seed", 0.0, -1000, 1000)
_GROOVE = ("Groove Width", 0.05, 0, 0.40)
_BEVEL = ("Bevel", 0.12, 0, 0.45)

_PRESETS = {
    "Checker": (_checker, 7.0, ("checker", "checkered", "市松"),
                (("Aspect", 1.0, 0.1, 8), _ANGLE, _SOFTNESS)),
    "Hazard Stripes": (_hazard, 6.0, ("hazard", "stripes", "斜め", "警戒縞"),
                       (("Angle", 0.785398, -math.tau, math.tau), _DUTY, _SOFTNESS)),
    "Polka Dots": (_dots, 7.0, ("polka", "dots", "水玉", "千鳥"),
                   (("Radius", 0.31, 0.01, 0.49), ("Stagger", 1.0, 0, 1), _SOFTNESS)),
    "Brick Tile": (_brick, 3.0, ("brick", "tile", "レンガ", "目地"),
                   (("Row Height", 0.25, 0.03, 2), ("Mortar Width", 0.026, 0.001, 0.12),
                    ("Mortar Smooth", 0.65, 0, 1), ("Offset", 0.5, 0, 1))),
    "Herringbone": (_herringbone, 12.0, ("herringbone", "parquet", "ヘリンボーン", "寄木"),
                    (("Block Ratio", 3.0, 2, 12), _GROOVE, _BEVEL, _ANGLE)),
    "Camo": (_camo, 5.0, ("camo", "camouflage", "迷彩"),
             (("Distortion", 0.32, 0, 2), ("Sharpness", 0.75, 0, 1), ("Pattern Balance", 0.5, 0, 1), _SEED)),
    "Circuit Traces": (_circuit, 9.0, ("circuit", "pcb", "基板", "配線"),
                       (("Trace Width", 0.07, 0.01, 0.3), ("Pad Size", 0.17, 0.01, 0.40), _SEED)),
    "Voronoi Mosaic": (_mosaic, 6.0, ("voronoi", "mosaic", "モザイク", "タイル"),
                       (_GROOVE, _BEVEL, ("Randomness", 0.85, 0, 1), _SEED)),
    "Radial Stripes": (_radial, 6.0, ("radial", "sectors", "放射", "セクター"),
                       (("Segments", 12.0, 1, 64), _DUTY, _SOFTNESS,
                        ("Center X", 0.5, -2, 2), ("Center Y", 0.5, -2, 2))),
}


def _builder(name, formula, scale, controls):
    def build():
        tree, inputs, outputs, vector = new_preset(name, "bp_is_pattern_preset", "UV")
        for socket in ("Mask", "Height"):
            _add_socket(tree, socket, "OUTPUT", "NodeSocketFloat", min_val=0.0, max_val=1.0)
        _add_socket(tree, "Color", "OUTPUT", "NodeSocketColor")
        float_sockets(tree, (("Scale", scale, 0.01, 500), *controls))
        _add_socket(tree, "Color A", "INPUT", "NodeSocketColor", default=(0.08, 0.08, 0.08, 1.0))
        _add_socket(tree, "Color B", "INPUT", "NodeSocketColor", default=(0.92, 0.92, 0.92, 1.0))
        float_sockets(tree, (("Invert", 0.0, 0, 1),))
        mask, height = formula(tree, vector, inputs)
        inverted = {}
        for socket, value in (("Mask", mask), ("Height", height)):
            if value not in inverted:
                complement = math_node(tree, "SUBTRACT", 1.0, value)
                inverted[value] = mix(tree, "FLOAT", inputs["Invert"], value, complement)
            connect(tree, inverted[value], outputs[socket])
        color = mix(tree, "RGBA", inverted[mask], inputs["Color A"], inputs["Color B"])
        connect(tree, color, outputs["Color"])
        layout(tree)
        return tree
    return build


PATTERN_PRESETS_SPECS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    name: ("patterns", "bp_library", ("pattern", "模様", *tags))
    for name, (_formula, _scale, tags, _controls) in _PRESETS.items()
}
PATTERN_PRESETS_BUILDERS: dict[str, Callable[[], bpy.types.ShaderNodeTree]] = {
    name: _builder(name, formula, scale, controls)
    for name, (formula, scale, _tags, controls) in _PRESETS.items()
}
