"""Node construction helpers shared by the grunge and pattern presets."""

import bpy

from .node_builders import _add_normal_fallback, _add_socket, mix_sockets


def new_preset(name, flag, coordinate):
    tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
    tree[flag] = True
    inputs = tree.nodes.new("NodeGroupInput")
    output = tree.nodes.new("NodeGroupOutput")
    inputs.location = (-700, 220)
    output.location = (700, 220)
    _add_socket(tree, "Vector", "INPUT", "NodeSocketVector", default=(0.0, 0.0, 0.0))
    texcoord = tree.nodes.new("ShaderNodeTexCoord")
    texcoord.location = (-700, -80)
    vector = _add_normal_fallback(tree, inputs.outputs["Vector"], texcoord.outputs[coordinate],
                                  loc_x=-440, loc_y=-100)
    return tree, inputs.outputs, output.inputs, vector


def float_sockets(tree, inputs):
    for name, default, minimum, maximum in inputs:
        _add_socket(tree, name, "INPUT", "NodeSocketFloat", default=default,
                    min_val=minimum, max_val=maximum)


def connect(tree, source, destination):
    if isinstance(source, bpy.types.NodeSocket):
        tree.links.new(source, destination)
    else:
        destination.default_value = source


def math_node(tree, operation, *values, clamp=False):
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = clamp
    for value, socket in zip(values, node.inputs):
        connect(tree, value, socket)
    return node.outputs[0]


def vector_math(tree, operation, *values):
    node = tree.nodes.new("ShaderNodeVectorMath")
    node.operation = operation
    for value, socket in zip(values, node.inputs):
        connect(tree, value, socket)
    return node.outputs["Vector"] if operation != "LENGTH" else node.outputs["Value"]


def map_range(tree, value, low, high, out_low=0.0, out_high=1.0, *, smooth=False):
    node = tree.nodes.new("ShaderNodeMapRange")
    node.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
    node.clamp = True
    for name, source in (("Value", value), ("From Min", low), ("From Max", high),
                         ("To Min", out_low), ("To Max", out_high)):
        connect(tree, source, node.inputs[name])
    return node.outputs["Result"]


def mix(tree, kind, factor, a, b):
    node = tree.nodes.new("ShaderNodeMix")
    node.data_type = kind
    node.clamp_factor = True
    fac, low, high, result = mix_sockets(node)
    for source, destination in ((factor, fac), (a, low), (b, high)):
        connect(tree, source, destination)
    return result


def noise(tree, vector, seed, scale, detail, roughness, *, kind="FBM"):
    node = tree.nodes.new("ShaderNodeTexNoise")
    node.noise_dimensions = "4D"
    node.noise_type = kind
    for name, source in (("Vector", vector), ("W", seed), ("Scale", scale),
                         ("Detail", detail), ("Roughness", roughness)):
        connect(tree, source, node.inputs[name])
    return node.outputs


def voronoi(tree, vector, seed, scale, *, feature="F1", distance="EUCLIDEAN",
            randomness=1.0):
    node = tree.nodes.new("ShaderNodeTexVoronoi")
    node.voronoi_dimensions = "4D"
    node.feature = feature
    if feature != "DISTANCE_TO_EDGE":
        node.distance = distance
    for name, source in (("Vector", vector), ("W", seed), ("Scale", scale),
                         ("Randomness", randomness)):
        connect(tree, source, node.inputs[name])
    return node.outputs


def rotate(tree, vector, angle):
    node = tree.nodes.new("ShaderNodeVectorRotate")
    node.rotation_type = "Z_AXIS"
    connect(tree, vector, node.inputs["Vector"])
    connect(tree, angle, node.inputs["Angle"])
    return node.outputs[0]


def separate(tree, vector):
    node = tree.nodes.new("ShaderNodeSeparateXYZ")
    connect(tree, vector, node.inputs[0])
    return tuple(node.outputs)


def combine(tree, x, y, z=0.0):
    node = tree.nodes.new("ShaderNodeCombineXYZ")
    for source, destination in zip((x, y, z), node.inputs):
        connect(tree, source, destination)
    return node.outputs[0]


def luminance(tree, source):
    node = tree.nodes.new("ShaderNodeRGBToBW")
    connect(tree, source, node.inputs[0])
    return node.outputs[0]


def warp(tree, vector, seed, scale, strength):
    color = noise(tree, vector, seed, scale, 3.0, 0.65)["Color"]
    centered = vector_math(tree, "SUBTRACT", color, (0.5, 0.5, 0.5))
    node = tree.nodes.new("ShaderNodeVectorMath")
    node.operation = "SCALE"
    connect(tree, centered, node.inputs[0])
    connect(tree, strength, node.inputs["Scale"])
    return vector_math(tree, "ADD", vector, node.outputs["Vector"])


def layout(tree):
    """Lay out each dependency level in a column so the generated graph is editable."""
    upstream = {node: set() for node in tree.nodes}
    for link in tree.links:
        upstream[link.to_node].add(link.from_node)
    levels = {}
    column_sizes = {}

    def level(node):
        if node not in levels:
            levels[node] = 1 + max((level(source) for source in upstream[node]), default=-1)
        return levels[node]

    for node in tree.nodes:
        col = level(node)
        row = column_sizes.get(col, 0)
        node.location = (col * 215, -row)
        column_sizes[col] = row + (max(150, len(node.inputs) * 22) + 100)
