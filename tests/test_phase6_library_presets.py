"""Phase 6 Verification Gate: User Material Library & Game Engine Auto-Export Bake Presets."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import bpy
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _png_color_type(path: Path) -> int:
    """Return PNG IHDR color_type byte on disk (0=BW, 2=RGB, 6=RGBA)."""
    header = path.read_bytes()[:26]
    assert len(header) >= 26 and header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {path}"
    return int(header[25])


def _load_rgba(path: Path, is_data: bool = True) -> tuple[np.ndarray, int]:
    im = bpy.data.images.load(str(path), check_existing=False)
    try:
        im.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
        if hasattr(im, "alpha_mode"):
            im.alpha_mode = "STRAIGHT"
        w, h = im.size[0], im.size[1]
        disk_ct = _png_color_type(path) if path.suffix.lower() == ".png" else int(im.channels)
        buf = np.empty(w * h * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4)).copy(), disk_ct
    finally:
        bpy.data.images.remove(im, do_unlink=True)


def _select_only(objs: list[bpy.types.Object], active: bpy.types.Object) -> None:
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active


class _RecLayout:
    """Dummy UILayout recording drawn property, label, alert, enabled/active, and operator calls."""

    def __init__(
        self,
        props_seen: list[str],
        ops_seen: list[str],
        labels_seen: list[str],
        ops_enabled: dict[str, list[bool]] | None = None,
        ops_active: dict[str, list[bool]] | None = None,
        labels_alert: list[tuple[str, bool]] | None = None,
        _enabled: bool = True,
        _active: bool = True,
        _alert: bool = False,
        op_icons: list[tuple[str, str]] | None = None,
    ) -> None:
        self.props_seen = props_seen
        self.ops_seen = ops_seen
        self.labels_seen = labels_seen
        self.ops_enabled = ops_enabled if ops_enabled is not None else {}
        self.ops_active = ops_active if ops_active is not None else {}
        self.labels_alert = labels_alert if labels_alert is not None else []
        self._enabled = _enabled
        self._active = _active
        self._alert = _alert
        self.op_icons = op_icons if op_icons is not None else []
        self.scale_y = 1.0
        self.ui_units_x = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, val: bool) -> None:
        self._enabled = bool(val)

    @property
    def active(self) -> bool:
        return self._active

    @active.setter
    def active(self, val: bool) -> None:
        self._active = bool(val)

    @property
    def alert(self) -> bool:
        return self._alert

    @alert.setter
    def alert(self, val: bool) -> None:
        self._alert = bool(val)

    def _child(self) -> "_RecLayout":
        return _RecLayout(
            self.props_seen,
            self.ops_seen,
            self.labels_seen,
            self.ops_enabled,
            self.ops_active,
            self.labels_alert,
            _enabled=self._enabled,
            _active=self._active,
            _alert=self._alert,
            op_icons=self.op_icons,
        )

    def __getattr__(self, _name: str):
        def _sub(*_a, **_kw):
            return self._child()
        return _sub

    def panel(self, *_a, **_kw):
        return (self._child(), self._child())

    def label(self, text: str = "", **_kw):
        if text:
            self.labels_seen.append(str(text))
            self.labels_alert.append((str(text), self._alert))

    def prop(self, _data, prop_name: str, **_kw):
        self.props_seen.append(str(prop_name))

    def operator(self, idname: str, **_kw):
        sid = str(idname)
        self.ops_seen.append(sid)
        self.ops_enabled.setdefault(sid, []).append(self._enabled)
        self.ops_active.setdefault(sid, []).append(self._active)
        self.op_icons.append((sid, str(_kw.get("icon", ""))))
        return SimpleNamespace(
            use_scene_preset=True,
            item_id="",
            mode="ASSIGN",
            node_name="",
            from_library=False,
            preset_type="",
            option="",
            attribute_name="",
            frame_preset="",
            delta=0,
            empty_name="",
            module="",
            refresh=False,
            preset="DEFAULT",
        )


def _reset_bake_props(props) -> None:
    props.bake_engine_preset = "CUSTOM"
    props.bake_auto_detect_alpha = True
    props.bake_pack_alpha_in_color = False
    props.map_size = "256"
    props.bake_half_res_grayscale = False
    props.bake_samples_data = 2
    props.bake_samples_ao = 4
    props.bake_denoise_ao = False
    props.bake_image_format = "PNG"
    props.bake_png_compression = 90
    props.bake_normal_16bit = False
    props.bake_custom_colorspace = False
    props.bake_make_color = False
    props.bake_make_roughness = False
    props.bake_make_metallic = False
    props.bake_make_normal = False
    props.bake_normal_directx = False
    props.bake_make_ao = False
    props.bake_make_alpha = False
    props.bake_make_height = False
    props.bake_make_emission = False
    props.bake_combine_channels = False
    props.bake_red_channel = "ao"
    props.bake_green_channel = "roughness"
    props.bake_blue_channel = "metallic"
    props.bake_alpha_channel = "none"
    props.bake_auto_set = False
    props.bake_precache_ao_bevel = True
    props.bake_make_selected_to_active = False
    props.bake_in_image = None
    props.udim_baking = False
    props.udim_count = 1
    props.bake_name_template = "{obj}_{map}"


def _test_user_material_library(tmp_dir: Path) -> None:
    from blend_painter_3d.core import connections, library_loader, node_builders, user_materials
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type, get_scene_props
    from blend_painter_3d.ui import shader_panels, view3d_panels

    lib_dir = tmp_dir / "user_mat_lib"
    orig_get_prefs = user_materials.get_addon_preferences
    user_materials.get_addon_preferences = lambda _ctx=None: SimpleNamespace(user_materials_dir=str(lib_dir))
    user_materials.invalidate_user_material_cache()

    try:
        orig_scene = bpy.context.scene
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1.0, location=(0.0, 0.0, 0.0))
        hero = bpy.context.active_object
        hero.name = "HeroSceneMesh"

        mat = bpy.data.materials.new("TitaniumScratchMat")
        hero.data.materials.append(mat)
        nt = ensure_material_node_tree(mat)
        bsdf = get_node_by_type(nt.nodes, "BSDF_PRINCIPLED")

        layer = node_builders.instantiate_core_node(nt, "BP_LAYER")
        mixer = node_builders.instantiate_core_node(nt, "BP_DYNAMIC_MIXER")
        grunge = library_loader.append_node_group("BP Grunge", nt, location=(-700, -100))

        mixer.inputs["Base Color"].default_value = (0.15, 0.25, 0.45, 1.0)
        mixer.inputs["Color 1"].default_value = (0.85, 0.35, 0.15, 1.0)
        mixer.inputs["Mask 1"].default_value = 0.5
        layer.inputs["Metallic"].default_value = 0.9
        nt.links.new(grunge.outputs["Roughness"], layer.inputs["Roughness"])

        # Add an in-memory GENERATED paint mask image AND a scene MESH TexCoord ref
        paint_img = bpy.data.images.new("InMemoryPaintMask", 16, 16, alpha=True)
        paint_img.colorspace_settings.name = "Non-Color"
        p_arr = np.full((16, 16, 4), 0.72, dtype=np.float32)
        p_arr[:, :, 3] = 1.0
        paint_img.pixels.foreach_set(p_arr.ravel())

        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = paint_img
        tex.location = (-500, -250)
        nt.links.new(tex.outputs["Color"], layer.inputs["Alpha"])

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.object = hero
        tc.location = (-900, 100)
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.location = (-720, 100)
        nt.links.new(tc.outputs["Object"], mapping.inputs["Vector"])
        nt.links.new(mixer.outputs["Color"], layer.inputs["Color"])
        connections.connect_to_bsdf(nt, layer, bsdf)

        # Attach stale baker metadata to confirm save strips them cleanly
        mat["bp_is_baked"] = True
        mat["bp_owner_obj_ref"] = hero
        mat["bp_baked_file_Color"] = "C:/fake/Color.png"

        res = bpy.ops.bp.save_user_material(
            mat_name="傷ありチタン_01",
            category="METAL",
            tags="titanium,scratched,ui-test",
            pack_textures=True,
            overwrite=True,
        )
        assert res == {"FINISHED"}, f"Save operator failed: {res}"

        # Confirm scene preservation & non-leakage
        assert bpy.context.scene == orig_scene, "Active scene changed during thumbnail render!"
        assert paint_img.packed_file is None, "Live GENERATED image must remain unpacked!"
        assert mat.get("bp_is_baked") is True, "Original material metadata mutated!"
        assert tc.object == hero, "Original TexCoord.object mutated!"
        assert not any("#bp_mat_thumb" in sc.name for sc in bpy.data.scenes), "Thumbnail scene leaked!"
        assert not any("#bp_mat_thumb" in o.name for o in bpy.data.objects), "Thumbnail object leaked!"
        assert not any("#bp_mat_thumb" in m.name for m in bpy.data.meshes), "Thumbnail mesh leaked!"

        entries = user_materials.scan_user_materials(bpy.context, force=True)
        assert len(entries) == 1, f"Expected 1 saved entry, got {len(entries)}"
        entry = entries[0]
        assert entry.name == "傷ありチタン_01"
        assert entry.category == "METAL"
        assert entry.has_alpha is True
        assert entry.blend_path.exists() and entry.meta_path.exists() and entry.thumb_path.exists()
        assert entry.thumb_path.stat().st_size > 1000

        # Confirm HeroSceneMesh was NOT pulled into the saved .blend
        with bpy.data.libraries.load(str(entry.blend_path), link=False) as (df, _dt):
            assert "HeroSceneMesh" not in df.objects and "HeroSceneMesh" not in df.meshes, (
                f"Scene mesh leaked into .blend: objs={list(df.objects)}, meshes={list(df.meshes)}"
            )

        # Test enum previews & rendered thumbnail image quality
        props = get_scene_props()
        items = user_materials.get_filtered_user_material_items(props, bpy.context)
        assert items and items[0][0] == entry.slug, f"Invalid preview enum item: {items}"
        assert bpy.app.background or items[0][3] > 0, f"Expected non-zero icon_id in GUI: {items}"
        assert user_materials._user_mat_previews is not None and entry.slug in user_materials._user_mat_previews
        thumb_arr, thumb_ct = _load_rgba(entry.thumb_path, is_data=False)
        assert thumb_arr.shape[:2] == (192, 192) and thumb_ct == 6 and float(thumb_arr[:, :, :3].std()) > 0.02

        props.user_mat_search = "scratched"
        assert len(user_materials.filter_user_materials(bpy.context)) == 1
        props.user_mat_category = "WOOD"
        assert len(user_materials.filter_user_materials(bpy.context)) == 0
        bpy.ops.bp.clear_user_material_search()
        props.user_mat_category = "ALL"
        assert len(user_materials.filter_user_materials(bpy.context)) == 1

        # Smoke draw UI panels
        p_seen, o_seen, l_seen = [], [], []
        shader_panels.BP_PT_ShaderUserMaterials.draw(
            SimpleNamespace(layout=_RecLayout(p_seen, o_seen, l_seen)), bpy.context
        )
        view3d_panels.BP_PT_View3DUserMaterials.draw(
            SimpleNamespace(layout=_RecLayout(p_seen, o_seen, l_seen)), bpy.context
        )
        assert "bp.save_user_material" in o_seen and "bp.load_user_material" in o_seen

        # Apply to fresh cube
        bpy.ops.mesh.primitive_cube_add(size=1.5, location=(5.0, 0.0, 0.0))
        target_cube = bpy.context.active_object
        target_cube.name = "ReloadTargetCube"
        res_load = bpy.ops.bp.load_user_material(item_id=entry.slug, mode="ASSIGN")
        assert res_load == {"FINISHED"}
        loaded_mat = target_cube.active_material
        assert loaded_mat is not None and loaded_mat != mat
        assert "bp_is_baked" not in loaded_mat and "bp_owner_obj_ref" not in loaded_mat
        l_nt = loaded_mat.node_tree
        loaded_tex = next((n for n in l_nt.nodes if n.type == "TEX_IMAGE"), None)
        assert loaded_tex is not None and loaded_tex.image is not None and loaded_tex.image.packed_file is not None
        lw, lh = loaded_tex.image.size[0], loaded_tex.image.size[1]
        lbuf = np.empty(lw * lh * 4, dtype=np.float32)
        loaded_tex.image.pixels.foreach_get(lbuf)
        assert abs(float(lbuf.reshape((lh, lw, 4))[:, :, 0].mean()) - 0.72) < 0.03

        # Append mode
        res_app = bpy.ops.bp.load_user_material(item_id=entry.slug, mode="APPEND")
        assert res_app == {"FINISHED"}

        # Overwrite same name under new category
        res_ov = bpy.ops.bp.save_user_material(
            mat_name="傷ありチタン_01",
            category="PAINTED",
            tags="updated",
            pack_textures=True,
            overwrite=True,
        )
        assert res_ov == {"FINISHED"}
        assert len(user_materials.scan_user_materials(bpy.context, force=True)) == 1
        assert user_materials.get_user_material_entry(entry.slug, bpy.context).category == "PAINTED"

        # Delete entry cleanly
        res_del = bpy.ops.bp.delete_user_material(item_id=entry.slug)
        assert res_del == {"FINISHED"}
        assert len(user_materials.scan_user_materials(bpy.context, force=True)) == 0
        print("[PASS] User Material Library: save, pack GENERATED tex, zero mesh leak, Japanese name, thumb render, load, overwrite, delete verified")
    finally:
        user_materials.get_addon_preferences = orig_get_prefs
        user_materials.invalidate_user_material_cache()


def _test_shader_alpha_emission_detection() -> None:
    from blend_painter_3d.core import bake_presets, connections, node_builders
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type

    # 1. Plain opaque Principled BSDF
    m_plain = bpy.data.materials.new("DetectPlainOpaque")
    nt1 = ensure_material_node_tree(m_plain)
    bsdf1 = get_node_by_type(nt1.nodes, "BSDF_PRINCIPLED")
    bsdf1.inputs["Emission Strength"].default_value = 0.0
    f1 = bake_presets.analyze_material_export_features(m_plain)
    assert not f1.has_alpha and not f1.has_emission, f"False positive on plain opaque: {f1}"

    # 2. Opaque single BP Layer connected via connect_to_bsdf (Alpha socket IS linked, but Alpha=1.0!)
    m_layer_op = bpy.data.materials.new("DetectOpaqueLayer")
    nt2 = ensure_material_node_tree(m_layer_op)
    bsdf2 = get_node_by_type(nt2.nodes, "BSDF_PRINCIPLED")
    l_op = node_builders.instantiate_core_node(nt2, "BP_LAYER")
    connections.connect_to_bsdf(nt2, l_op, bsdf2)
    f2 = bake_presets.analyze_material_export_features(m_layer_op)
    assert not f2.has_alpha and not f2.has_emission, f"False positive on opaque BP Layer: {f2}"

    # 3. Opaque 2-layer BP Mix Layers (shared BP Layer trees! Fix A test!)
    m_2layer_op = bpy.data.materials.new("DetectOpaque2Layer")
    nt3 = ensure_material_node_tree(m_2layer_op)
    bsdf3 = get_node_by_type(nt3.nodes, "BSDF_PRINCIPLED")
    node_builders.build_smart_layers(nt3, count=2, target_node=bsdf3)
    f3 = bake_presets.analyze_material_export_features(m_2layer_op)
    assert not f3.has_alpha and not f3.has_emission, f"False positive on opaque 2-layer Mix: {f3}"

    # 4. BP Layer with Alpha = 0.45 -> True
    l_op.inputs["Alpha"].default_value = 0.45
    f4 = bake_presets.analyze_material_export_features(m_layer_op)
    assert f4.has_alpha and not f4.has_emission, f"Missed BP Layer Alpha=0.45: {f4}"
    l_op.inputs["Alpha"].default_value = 1.0

    # 5. BP Mix Layers dead branch vs live branch with Noise texture on Layer 2 Alpha
    mix3 = next(n for n in nt3.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.get("bp_is_mix_layers"))
    l_two = mix3.inputs["Alpha 2"].links[0].from_node
    noise3 = nt3.nodes.new("ShaderNodeTexNoise")
    nt3.links.new(noise3.outputs["Fac"], l_two.inputs["Alpha"])
    mix3.inputs["Mask"].default_value = 0.0
    f5_dead = bake_presets.analyze_material_export_features(m_2layer_op)
    assert not f5_dead.has_alpha, f"Dead branch (Mask=0) triggered Alpha false positive: {f5_dead}"
    mix3.inputs["Mask"].default_value = 0.5
    f5_live = bake_presets.analyze_material_export_features(m_2layer_op)
    assert f5_live.has_alpha, f"Live branch (Mask=0.5) missed Alpha: {f5_live}"

    # 6. Mix Shader(Transparent BSDF + Principled BSDF) -> True
    m_trans = bpy.data.materials.new("DetectMixTransparent")
    nt6 = ensure_material_node_tree(m_trans)
    out6 = next(n for n in nt6.nodes if n.type == "OUTPUT_MATERIAL")
    bsdf6 = get_node_by_type(nt6.nodes, "BSDF_PRINCIPLED")
    tr6 = nt6.nodes.new("ShaderNodeBsdfTransparent")
    msh6 = nt6.nodes.new("ShaderNodeMixShader")
    msh6.inputs["Fac"].default_value = 0.65
    nt6.links.new(tr6.outputs["BSDF"], msh6.inputs[1])
    nt6.links.new(bsdf6.outputs["BSDF"], msh6.inputs[2])
    nt6.links.new(msh6.outputs["Shader"], out6.inputs["Surface"])
    f6 = bake_presets.analyze_material_export_features(m_trans)
    assert f6.has_alpha, f"Missed Mix Shader Transparent BSDF: {f6}"

    # 7. Emission detection: black color with >0 strength -> False; non-black color + >0 strength -> True
    l_op.inputs["Emission Strength"].default_value = 2.0
    l_op.inputs["Emission Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    assert not bake_presets.analyze_material_export_features(m_layer_op).has_emission
    l_op.inputs["Emission Color"].default_value = (0.0, 0.6, 1.0, 1.0)
    f7 = bake_presets.analyze_material_export_features(m_layer_op)
    assert f7.has_emission and not f7.has_alpha, f"Missed emission on BP Layer: {f7}"

    print("[PASS] Shader Alpha & Emission auto-detection verified with zero false positives on opaque BP Layer / 2-Layer Mix")


def _test_game_engine_presets_and_bakes(tmp_dir: Path) -> None:
    from blend_painter_3d.core import baker, connections, node_builders
    from blend_painter_3d.core.context_utils import ensure_material_node_tree, get_node_by_type, get_scene_props
    from blend_painter_3d.ui import view3d_panels

    props = get_scene_props()

    def _new_plane(name: str, x: float) -> bpy.types.Object:
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(x, 20.0, 0.0))
        obj = bpy.context.active_object
        obj.name = name
        return obj

    # Ground plane for non-trivial AO on Unity HDRP sphere
    bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 40.0, -1.0))

    # --- A. UNREAL on Opaque BP Layer ---
    obj_u_op = _new_plane("UEOpaque", 0.0)
    m_u_op = bpy.data.materials.new("MatUEOpaque")
    obj_u_op.data.materials.append(m_u_op)
    nt_u_op = ensure_material_node_tree(m_u_op)
    l_u_op = node_builders.instantiate_core_node(nt_u_op, "BP_LAYER")
    l_u_op.inputs["Color"].default_value = (0.6, 0.15, 0.08, 1.0)
    l_u_op.inputs["Roughness"].default_value = 0.40
    l_u_op.inputs["Metallic"].default_value = 0.85
    connections.connect_to_bsdf(nt_u_op, l_u_op, get_node_by_type(nt_u_op.nodes, "BSDF_PRINCIPLED"))

    _reset_bake_props(props)
    _select_only([obj_u_op], obj_u_op)
    assert bpy.ops.bp.apply_bake_preset(preset="UNREAL") == {"FINISHED"}
    assert props.bake_engine_preset == "UNREAL"
    assert props.bake_normal_directx is True and props.bake_make_normal is False
    assert props.bake_combine_channels is True
    assert props.bake_make_alpha is False and props.bake_pack_alpha_in_color is False

    ue_op_dir = tmp_dir / "ue_opaque"
    props.bake_output_dir = str(ue_op_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    files_ue_op = {p.name for p in ue_op_dir.iterdir()}
    assert files_ue_op == {
        "UEOpaque_Color.png",
        "UEOpaque_NDirectX.png",
        "UEOpaque_R-ao-G-roughness-B-metallic.png",
    }, f"Unexpected Unreal opaque outputs: {files_ue_op}"
    col_u_op, col_ct = _load_rgba(ue_op_dir / "UEOpaque_Color.png", is_data=False)
    assert col_ct == 2, f"Expected RGB PNG (color_type=2) on opaque Unreal, got {col_ct}"
    orm_u_op, orm_ct = _load_rgba(ue_op_dir / "UEOpaque_R-ao-G-roughness-B-metallic.png", is_data=True)
    assert orm_ct == 2 and abs(orm_u_op[:, :, 1].mean() - 0.40) < 0.03 and abs(orm_u_op[:, :, 2].mean() - 0.85) < 0.03

    # --- B. UNREAL on Alpha (0.40) + Emission Material ---
    obj_u_al = _new_plane("UEAlphaEmit", 4.0)
    m_u_al = bpy.data.materials.new("MatUEAlphaEmit")
    obj_u_al.data.materials.append(m_u_al)
    nt_u_al = ensure_material_node_tree(m_u_al)
    l_u_al = node_builders.instantiate_core_node(nt_u_al, "BP_LAYER")
    l_u_al.inputs["Color"].default_value = (0.5, 0.25, 0.05, 1.0)
    l_u_al.inputs["Alpha"].default_value = 0.40
    l_u_al.inputs["Emission Color"].default_value = (0.1, 0.7, 0.9, 1.0)
    l_u_al.inputs["Emission Strength"].default_value = 1.8
    connections.connect_to_bsdf(nt_u_al, l_u_al, get_node_by_type(nt_u_al.nodes, "BSDF_PRINCIPLED"))

    _reset_bake_props(props)
    _select_only([obj_u_al], obj_u_al)
    assert bpy.ops.bp.apply_bake_preset(preset="UNREAL") == {"FINISHED"}
    assert props.bake_make_alpha is True and props.bake_pack_alpha_in_color is True
    assert props.bake_make_emission is True
    props.bake_auto_set = True
    ue_al_dir = tmp_dir / "ue_alpha_emit"
    props.bake_output_dir = str(ue_al_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    files_ue_al = {p.name for p in ue_al_dir.iterdir()}
    assert "UEAlphaEmit_Alpha.png" not in files_ue_al, "Standalone Alpha should NOT exist when packed in Color!"
    assert "UEAlphaEmit_EmissionColor.png" in files_ue_al and "UEAlphaEmit_EmissionStrength.png" in files_ue_al
    col_u_al, col_al_ct = _load_rgba(ue_al_dir / "UEAlphaEmit_Color.png", is_data=False)
    assert col_al_ct == 6, f"Expected RGBA PNG (color_type=6), got {col_al_ct}"
    assert abs(col_u_al[:, :, 3].mean() - 0.40) < 0.03, f"Alpha mismatch: {col_u_al[:, :, 3].mean()}"
    # Verify accurate sRGB linear channels (~0.7372 -> sRGB -> ~0.7372 linear)
    assert abs(col_u_al[:, :, 0].mean() - 0.737) < 0.04 and abs(col_u_al[:, :, 2].mean() - 0.247) < 0.04
    baked_bsdf_ue = get_node_by_type(obj_u_al.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
    assert baked_bsdf_ue.inputs["Alpha"].is_linked and baked_bsdf_ue.inputs["Alpha"].links[0].from_socket.name == "Alpha"

    # --- C. UNITY_URP on Mix Shader(Transparent BSDF, Principled BSDF) + Smoothness + Auto-Assign ---
    obj_urp = _new_plane("UnityURPCutout", 8.0)
    m_urp = bpy.data.materials.new("MatUnityURP")
    obj_urp.data.materials.append(m_urp)
    nt_urp = ensure_material_node_tree(m_urp)
    out_urp = get_node_by_type(nt_urp.nodes, "OUTPUT_MATERIAL")
    bsdf_urp = get_node_by_type(nt_urp.nodes, "BSDF_PRINCIPLED")
    bsdf_urp.inputs["Base Color"].default_value = (0.2, 0.7, 0.3, 1.0)
    bsdf_urp.inputs["Metallic"].default_value = 0.80
    bsdf_urp.inputs["Roughness"].default_value = 0.25
    tr_urp = nt_urp.nodes.new("ShaderNodeBsdfTransparent")
    msh_urp = nt_urp.nodes.new("ShaderNodeMixShader")
    msh_urp.inputs["Fac"].default_value = 0.65
    nt_urp.links.new(tr_urp.outputs["BSDF"], msh_urp.inputs[1])
    nt_urp.links.new(bsdf_urp.outputs["BSDF"], msh_urp.inputs[2])
    nt_urp.links.new(msh_urp.outputs["Shader"], out_urp.inputs["Surface"])

    _reset_bake_props(props)
    _select_only([obj_urp], obj_urp)
    assert bpy.ops.bp.apply_bake_preset(preset="UNITY_URP") == {"FINISHED"}
    props.bake_auto_set = True
    urp_dir = tmp_dir / "unity_urp"
    props.bake_output_dir = str(urp_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    files_urp = {p.name for p in urp_dir.iterdir()}
    assert files_urp == {
        "UnityURPCutout_Color.png",
        "UnityURPCutout_AO.png",
        "UnityURPCutout_Normal.png",
        "UnityURPCutout_R-metallic-A-smoothness.png",
    }, f"Unexpected Unity URP outputs: {files_urp}"
    urp_col, urp_cct = _load_rgba(urp_dir / "UnityURPCutout_Color.png", is_data=False)
    assert urp_cct == 6 and abs(urp_col[:, :, 3].mean() - 0.65) < 0.03
    assert urp_col[:, :, 1].mean() > 0.75, "Transparent branch bled white/black into Base Color!"
    urp_ms, urp_mct = _load_rgba(urp_dir / "UnityURPCutout_R-metallic-A-smoothness.png", is_data=True)
    assert urp_mct == 6
    assert abs(urp_ms[:, :, 0].mean() - 0.80) < 0.03
    assert abs(urp_ms[:, :, 3].mean() - 0.75) < 0.03, f"Smoothness != 1-Roughness: {urp_ms[:, :, 3].mean()}"
    baked_bsdf_urp = get_node_by_type(obj_urp.active_material.node_tree.nodes, "BSDF_PRINCIPLED")
    assert baked_bsdf_urp.inputs["Alpha"].is_linked
    assert baked_bsdf_urp.inputs["Metallic"].is_linked
    assert baked_bsdf_urp.inputs["Roughness"].is_linked
    assert baked_bsdf_urp.inputs["Roughness"].links[0].from_node.type == "MATH"

    # --- D. UNITY_HDRP with Roughness=1.0 (Smoothness=0.0!) STRAIGHT RGBA check ---
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=0.8, location=(0.0, 40.0, 0.0))
    obj_hdrp = bpy.context.active_object
    obj_hdrp.name = "UnityHDRPRough"
    m_hdrp = bpy.data.materials.new("MatUnityHDRP")
    obj_hdrp.data.materials.append(m_hdrp)
    nt_hdrp = ensure_material_node_tree(m_hdrp)
    bsdf_hdrp = get_node_by_type(nt_hdrp.nodes, "BSDF_PRINCIPLED")
    bsdf_hdrp.inputs["Metallic"].default_value = 0.75
    bsdf_hdrp.inputs["Roughness"].default_value = 1.0  # Smoothness == 0.0!

    _reset_bake_props(props)
    _select_only([obj_hdrp], obj_hdrp)
    assert bpy.ops.bp.apply_bake_preset(preset="UNITY_HDRP") == {"FINISHED"}
    hdrp_dir = tmp_dir / "unity_hdrp"
    props.bake_output_dir = str(hdrp_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    maskmap, mm_ct = _load_rgba(hdrp_dir / "UnityHDRPRough_R-metallic-G-ao-A-smoothness.png", is_data=True)
    assert mm_ct == 6
    zero_a_mask = maskmap[:, :, 3] < 0.01
    assert zero_a_mask.mean() > 0.95, f"Expected >95% UV pixels at Smoothness=0.0, got {zero_a_mask.mean():.3f}"
    assert abs(maskmap[zero_a_mask, 0].mean() - 0.75) < 0.03, (
        f"Premul alpha destroyed Metallic when Smoothness=0.0! Got R={maskmap[zero_a_mask, 0].mean()}"
    )
    assert maskmap[zero_a_mask, 1].mean() > 0.35, (
        f"Premul alpha destroyed AO when Smoothness=0.0! Got G={maskmap[zero_a_mask, 1].mean()}"
    )

    # --- E. GLTF & GODOT Presets + JPEG -> PNG upgrade when RGBA Color ---
    _reset_bake_props(props)
    _select_only([obj_u_al], obj_u_al)
    assert bpy.ops.bp.apply_bake_preset(preset="GLTF") == {"FINISHED"}
    assert props.bake_make_normal is True and props.bake_normal_directx is False
    props.bake_image_format = "JPEG"
    gltf_dir = tmp_dir / "gltf_jpg_upgrade"
    props.bake_output_dir = str(gltf_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    assert (gltf_dir / "UEAlphaEmit_Color.png").exists(), "JPEG should auto-upgrade to PNG when Color has Alpha!"

    _reset_bake_props(props)
    _select_only([obj_u_op], obj_u_op)
    assert bpy.ops.bp.apply_bake_preset(preset="GODOT") == {"FINISHED"}
    assert props.bake_make_normal is True and props.bake_combine_channels is True

    # --- F. Multi-object mixed batch (Opaque + Alpha) under UNREAL + auto_detect=True ---
    _reset_bake_props(props)
    _select_only([obj_u_op, obj_u_al], obj_u_op)
    assert bpy.ops.bp.apply_bake_preset(preset="UNREAL") == {"FINISHED"}
    batch_dir = tmp_dir / "mixed_batch"
    props.bake_output_dir = str(batch_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    _, b_op_ct = _load_rgba(batch_dir / "UEOpaque_Color.png", is_data=False)
    b_al_arr, b_al_ct = _load_rgba(batch_dir / "UEAlphaEmit_Color.png", is_data=False)
    assert b_op_ct == 2, f"Opaque batch object expected RGB PNG (color_type=2), got {b_op_ct}"
    assert b_al_ct == 6 and abs(b_al_arr[:, :, 3].mean() - 0.40) < 0.03

    # --- G. BLENDER_PBR preset on alpha material -> standalone Alpha ---
    _reset_bake_props(props)
    _select_only([obj_u_al], obj_u_al)
    assert bpy.ops.bp.apply_bake_preset(preset="BLENDER_PBR") == {"FINISHED"}
    bl_dir = tmp_dir / "blender_pbr"
    props.bake_output_dir = str(bl_dir)
    assert baker.run_pbr_bake(bpy.context), props.baking_error
    assert (bl_dir / "UEAlphaEmit_Alpha.png").exists()
    assert _png_color_type(bl_dir / "UEAlphaEmit_Alpha.png") == 0
    _, bl_col_ct = _load_rgba(bl_dir / "UEAlphaEmit_Color.png", is_data=False)
    assert bl_col_ct == 2

    # --- H. Baker N-Panel UI draw smoke check ---
    p_seen, o_seen, l_seen = [], [], []
    view3d_panels.BP_PT_View3DBaker.draw(SimpleNamespace(layout=_RecLayout(p_seen, o_seen, l_seen)), bpy.context)
    assert "bake_engine_preset" in p_seen and "bp.apply_bake_preset" in o_seen
    assert any("Detected:" in txt for txt in l_seen)

    print("[PASS] Game Engine Presets (UE5, Unity URP/HDRP, glTF, Godot, Blender PBR) + RGBA STRAIGHT + Smoothness verified")


def _test_regressions_137_to_144(tmp_dir: Path) -> None:
    """Verify P1/P2 fixes #137, #138, #140, #141, #142, #143, and #144."""
    from blend_painter_3d.core import bake_presets, baker, user_materials
    from blend_painter_3d.core.context_utils import get_scene_props
    from blend_painter_3d.ui import view3d_panels

    props = get_scene_props(bpy.context)
    assert props is not None

    reg_lib_dir = tmp_dir / "user_mat_lib_137_144"
    orig_get_prefs = user_materials.get_addon_preferences
    user_materials.get_addon_preferences = lambda _ctx=None: SimpleNamespace(user_materials_dir=str(reg_lib_dir))
    user_materials.invalidate_user_material_cache()

    try:
        # --- Bug #137: load_user_material isolates shared Mesh data with slot.link='OBJECT' ---
        orig_shared_mat = bpy.data.materials.new("SharedOrigMat")
        src_lib_mat = bpy.data.materials.new("LibAssignMat137")
        src_lib_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.4, 0.1, 1.0)
        entry137 = user_materials.save_user_material(
            src_lib_mat,
            name="Lib Assign 137",
            render_thumbnail=False,
            context=bpy.context,
        )

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(10.0, 0.0, 0.0))
        shared_obj_a = bpy.context.active_object
        shared_obj_a.data.materials.append(orig_shared_mat)
        shared_obj_b = bpy.data.objects.new("SharedObjB", shared_obj_a.data)
        bpy.context.scene.collection.objects.link(shared_obj_b)
        _select_only([shared_obj_a], shared_obj_a)

        assert bpy.ops.bp.load_user_material(item_id=entry137.slug, mode="ASSIGN") == {"FINISHED"}
        assert shared_obj_a.material_slots[0].link == "OBJECT", "Selected linked-duplicate must switch slot.link='OBJECT'!"
        assert shared_obj_a.material_slots[0].material != orig_shared_mat
        assert shared_obj_b.material_slots[0].material == orig_shared_mat, (
            "Unselected linked-duplicate had its material overwritten!"
        )
        assert shared_obj_a.data.materials[0] == orig_shared_mat

        # Also test 0-slot shared mesh data isolation
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(12.0, 0.0, 0.0))
        empty_a = bpy.context.active_object
        empty_b = bpy.data.objects.new("EmptySharedB", empty_a.data)
        bpy.context.scene.collection.objects.link(empty_b)
        _select_only([empty_a], empty_a)
        assert bpy.ops.bp.load_user_material(item_id=entry137.slug, mode="ASSIGN") == {"FINISHED"}
        assert empty_a.material_slots[0].link == "OBJECT"
        assert empty_a.material_slots[0].material is not None
        assert empty_b.material_slots[0].material is None, "0-slot unselected linked-duplicate was mutated!"

        # --- Bug #138: Transactional staging preserves prior save on mid-save failure ---
        good_mat = bpy.data.materials.new("TransactionalMat")
        entry138 = user_materials.save_user_material(
            good_mat,
            name="Transactional Test",
            tags="initial",
            render_thumbnail=True,
            context=bpy.context,
        )
        orig_blend_bytes = entry138.blend_path.read_bytes()
        orig_meta_bytes = entry138.meta_path.read_bytes()
        orig_thumb_bytes = entry138.thumb_path.read_bytes()

        bad_mat = bpy.data.materials.new("FailingOverwriteMat")
        orig_thumb_fn = user_materials.render_material_thumbnail

        def _boom_thumb(*_a, **_kw):
            raise RuntimeError("Simulated mid-save thumbnail failure")

        user_materials.render_material_thumbnail = _boom_thumb
        try:
            raised = False
            try:
                user_materials.save_user_material(
                    bad_mat,
                    name="Transactional Test",
                    tags="corrupt",
                    overwrite=True,
                    render_thumbnail=True,
                    context=bpy.context,
                )
            except RuntimeError:
                raised = True
            assert raised, "Expected thumbnail failure to propagate!"
        finally:
            user_materials.render_material_thumbnail = orig_thumb_fn

        assert entry138.blend_path.read_bytes() == orig_blend_bytes, "Blend overwritten despite failed thumbnail!"
        assert entry138.meta_path.read_bytes() == orig_meta_bytes, "Metadata partially mutated on failed save!"
        assert entry138.thumb_path.read_bytes() == orig_thumb_bytes, "Thumbnail corrupted on failed save!"
        lib_dir = user_materials.get_user_materials_dir(bpy.context, create=False)
        leftover = [p.name for p in lib_dir.iterdir() if ".tmp" in p.name or p.name.startswith(".bp_save_")]
        assert not leftover, f"Leftover temp files/dirs in library: {leftover}"

        # Bug #138 (rollback failure): unrestored backups must be preserved in .bp_recovery_* and raise RuntimeError
        import os as _os138

        mat138_rb = bpy.data.materials.new("Mat138RollbackPreserved")
        mat138_rb.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.5, 0.8, 1.0)
        entry138_rb = user_materials.save_user_material(
            mat138_rb,
            name="Rollback Preserve 138",
            render_thumbnail=True,
            context=bpy.context,
        )
        orig_rb_blend = entry138_rb.blend_path.read_bytes()
        orig_rb_meta = entry138_rb.meta_path.read_bytes()
        orig_rb_thumb = entry138_rb.thumb_path.read_bytes()

        mat138_rb.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.1, 0.1, 1.0)
        orig_os_replace = user_materials.os.replace
        created_blocking_dir = False

        def _fail_publish_and_rollback(src, dst):
            nonlocal created_blocking_dir
            if (
                not created_blocking_dir
                and Path(dst) == entry138_rb.blend_path
                and ".bp_save_" in str(src)
            ):
                created_blocking_dir = True
                # Block BOTH forward replace and rollback os.replace(backup, final_blend)
                Path(dst).mkdir(parents=True, exist_ok=True)
            return orig_os_replace(src, dst)

        user_materials.os.replace = _fail_publish_and_rollback
        rb_recovery_dirs = []
        try:
            raised_rb = None
            try:
                user_materials.save_user_material(
                    mat138_rb,
                    name="Rollback Preserve 138",
                    overwrite=True,
                    render_thumbnail=True,
                    context=bpy.context,
                )
            except RuntimeError as exc:
                raised_rb = exc
            assert raised_rb is not None, "Expected RuntimeError when BOTH overwrite and rollback fail!"
            assert ".bp_recovery_" in str(raised_rb), f"Missing recovery directory path in error: {raised_rb}"

            rb_recovery_dirs = [
                p for p in lib_dir.iterdir()
                if p.is_dir() and p.name.startswith(".bp_recovery_")
            ]
            assert len(rb_recovery_dirs) == 1, f"Expected 1 recovery dir, got {rb_recovery_dirs}"
            rec_dir = rb_recovery_dirs[0]
            assert str(rec_dir) in str(raised_rb), f"Recovery dir {rec_dir} omitted from error: {raised_rb}"
            rec_blend = rec_dir / entry138_rb.blend_path.name
            assert rec_blend.is_file() and rec_blend.read_bytes() == orig_rb_blend, (
                "Unrestored backup .blend was lost or corrupted instead of preserved in recovery dir!"
            )
            assert entry138_rb.meta_path.read_bytes() == orig_rb_meta, "Metadata rollback failed!"
            assert entry138_rb.thumb_path.read_bytes() == orig_rb_thumb, "Thumbnail rollback failed!"
        finally:
            user_materials.os.replace = orig_os_replace
            if entry138_rb.blend_path.is_dir():
                shutil.rmtree(entry138_rb.blend_path, ignore_errors=True)
            for p_cln in (entry138_rb.blend_path, entry138_rb.meta_path, entry138_rb.thumb_path):
                if p_cln.is_file():
                    p_cln.unlink()
            for r_dir in rb_recovery_dirs:
                shutil.rmtree(r_dir, ignore_errors=True)
            user_materials.invalidate_user_material_cache()
            _os138.name  # reference explicit local alias clean

        # Bug #138 (recovery dir mkdtemp failure): backup_dir survives gc.collect() & matches error path
        import gc as _gc138

        mat138_nr = bpy.data.materials.new("Mat138NoRecDir")
        mat138_nr.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.3, 0.6, 0.4, 1.0)
        entry138_nr = user_materials.save_user_material(
            mat138_nr,
            name="Rollback NoRecDir 138",
            render_thumbnail=True,
            context=bpy.context,
        )
        orig_nr_blend = entry138_nr.blend_path.read_bytes()
        orig_nr_meta = entry138_nr.meta_path.read_bytes()
        orig_nr_thumb = entry138_nr.thumb_path.read_bytes()

        mat138_nr.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.2, 0.2, 1.0)
        orig_replace_nr = user_materials.os.replace
        orig_mkdtemp_nr = user_materials.tempfile.mkdtemp
        blocked_nr_dir = False

        def _fail_publish_and_rollback_nr(src, dst):
            nonlocal blocked_nr_dir
            if (
                not blocked_nr_dir
                and Path(dst) == entry138_nr.blend_path
                and ".bp_save_" in str(src)
            ):
                blocked_nr_dir = True
                Path(dst).mkdir(parents=True, exist_ok=True)
            return orig_replace_nr(src, dst)

        def _deny_recovery_mkdtemp(*args, **kwargs):
            prefix = kwargs.get("prefix") or (args[2] if len(args) > 2 else "")
            if str(prefix).startswith(".bp_recovery_"):
                raise PermissionError("Simulated recovery directory creation failure")
            return orig_mkdtemp_nr(*args, **kwargs)

        user_materials.os.replace = _fail_publish_and_rollback_nr
        user_materials.tempfile.mkdtemp = _deny_recovery_mkdtemp
        kept_stage_dirs = []
        try:
            raised_nr = None
            try:
                user_materials.save_user_material(
                    mat138_nr,
                    name="Rollback NoRecDir 138",
                    overwrite=True,
                    render_thumbnail=True,
                    context=bpy.context,
                )
            except RuntimeError as exc:
                raised_nr = exc
            _gc138.collect()
            assert raised_nr is not None, "Expected RuntimeError when overwrite, rollback, and recovery dir all fail!"

            kept_stage_dirs = [
                p for p in lib_dir.iterdir()
                if p.is_dir() and p.name.startswith(".bp_save_")
            ]
            assert len(kept_stage_dirs) == 1, f"Expected preserved stage_dir after GC, got {kept_stage_dirs}"
            backup_kept = kept_stage_dirs[0] / "backup"
            assert str(backup_kept) in str(raised_nr), (
                f"Fallback backup_dir {backup_kept} omitted from error: {raised_nr}"
            )
            bak_blend_nr = backup_kept / entry138_nr.blend_path.name
            assert bak_blend_nr.is_file() and bak_blend_nr.read_bytes() == orig_nr_blend, (
                "Fallback backup .blend disappeared after gc.collect()!"
            )
            assert entry138_nr.meta_path.read_bytes() == orig_nr_meta, "Metadata rollback failed!"
            assert entry138_nr.thumb_path.read_bytes() == orig_nr_thumb, "Thumbnail rollback failed!"
        finally:
            user_materials.os.replace = orig_replace_nr
            user_materials.tempfile.mkdtemp = orig_mkdtemp_nr
            if entry138_nr.blend_path.is_dir():
                shutil.rmtree(entry138_nr.blend_path, ignore_errors=True)
            for p_cln in (entry138_nr.blend_path, entry138_nr.meta_path, entry138_nr.thumb_path):
                if p_cln.is_file():
                    p_cln.unlink()
            for s_dir in kept_stage_dirs:
                shutil.rmtree(s_dir, ignore_errors=True)
            user_materials.invalidate_user_material_cache()

        # --- Bug #140: TILED UDIM packed image export + reload after deleting external folder ---
        udim_src_dir = tmp_dir / "udim_src_140"
        udim_src_dir.mkdir(parents=True, exist_ok=True)
        for tile_num, rgba in ((1001, (0.9, 0.1, 0.1, 1.0)), (1002, (0.1, 0.9, 0.1, 1.0))):
            ti = bpy.data.images.new(f"UDIMTile_{tile_num}", width=8, height=8, alpha=True)
            ti.pixels.foreach_set([c for _ in range(64) for c in rgba])
            ti.filepath_raw = str(udim_src_dir / f"albedo.{tile_num}.png")
            ti.file_format = "PNG"
            ti.save()
            bpy.data.images.remove(ti, do_unlink=True)

        udim_img = bpy.data.images.load(str(udim_src_dir / "albedo.1001.png"), check_existing=False)
        udim_img.source = "TILED"
        if 1002 not in {t.number for t in udim_img.tiles}:
            udim_img.tiles.new(tile_number=1002)
        udim_img.reload()

        mat_udim = bpy.data.materials.new("MatUDIM140")
        tn_udim = mat_udim.node_tree.nodes.new("ShaderNodeTexImage")
        tn_udim.image = udim_img
        mat_udim.node_tree.links.new(
            tn_udim.outputs["Color"],
            mat_udim.node_tree.nodes["Principled BSDF"].inputs["Base Color"],
        )

        entry140 = user_materials.save_user_material(
            mat_udim,
            name="UDIM Export 140",
            pack_textures=True,
            render_thumbnail=False,
            context=bpy.context,
        )
        shutil.rmtree(udim_src_dir)
        bpy.data.materials.remove(mat_udim, do_unlink=True)
        bpy.data.images.remove(udim_img, do_unlink=True)

        loaded_udim = user_materials.load_user_material(entry140.slug, context=bpy.context, mode="APPEND")
        assert loaded_udim is not None
        loaded_ti = next(n.image for n in loaded_udim.node_tree.nodes if n.type == "TEX_IMAGE")
        assert loaded_ti is not None and loaded_ti.source == "TILED"
        assert len(loaded_ti.packed_files) == 2, f"Expected 2 packed UDIM tiles, got {len(loaded_ti.packed_files)}"
        assert {t.number for t in loaded_ti.tiles} == {1001, 1002}

        # --- Bug #141: Already-packed but dirty image exports fresh edited pixels ---
        dirty_img = bpy.data.images.new("PackedDirty141", width=8, height=8, alpha=True)
        dirty_img.pixels.foreach_set([c for _ in range(64) for c in (0.0, 0.9, 0.0, 1.0)])
        dirty_img.pack()
        assert dirty_img.packed_file is not None and not dirty_img.is_dirty
        dirty_img.pixels.foreach_set([c for _ in range(64) for c in (0.05, 0.05, 0.95, 1.0)])
        assert dirty_img.is_dirty, "Setting pixels on packed image should mark is_dirty=True!"

        mat_dirty = bpy.data.materials.new("MatDirty141")
        tn_dirty = mat_dirty.node_tree.nodes.new("ShaderNodeTexImage")
        tn_dirty.image = dirty_img
        mat_dirty.node_tree.links.new(
            tn_dirty.outputs["Color"],
            mat_dirty.node_tree.nodes["Principled BSDF"].inputs["Base Color"],
        )
        entry141 = user_materials.save_user_material(
            mat_dirty,
            name="Dirty Packed 141",
            pack_textures=True,
            render_thumbnail=False,
            context=bpy.context,
        )
        bpy.data.materials.remove(mat_dirty, do_unlink=True)
        bpy.data.images.remove(dirty_img, do_unlink=True)

        loaded_dirty = user_materials.load_user_material(entry141.slug, context=bpy.context, mode="APPEND")
        loaded_dimg = next(n.image for n in loaded_dirty.node_tree.nodes if n.type == "TEX_IMAGE")
        px = np.empty(8 * 8 * 4, dtype=np.float32)
        loaded_dimg.pixels.foreach_get(px)
        px = px.reshape((8, 8, 4))
        assert px[:, :, 2].mean() > 0.85 and px[:, :, 1].mean() < 0.15, (
            f"Stale packed green exported instead of dirty blue! rgb={px[0, 0, :3]}"
        )

        # --- Bug #142: Decal Empty + parent/grandparent hierarchy + matrix_world driver isolation ---
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(14.0, 0.0, 0.0))
        hero_parent = bpy.context.active_object
        hero_parent.name = "HeroParentForEmpty142"
        grand_parent = bpy.data.objects.new("GrandParent142", None)
        bpy.context.scene.collection.objects.link(grand_parent)
        hero_parent.parent = grand_parent
        proj_empty = bpy.data.objects.new("SceneProjectorEmpty142", None)
        bpy.context.scene.collection.objects.link(proj_empty)
        proj_empty.parent = hero_parent
        proj_empty.location = (2.0, 1.0, 0.0)
        bpy.context.view_layer.update()

        decal_grp_tree = bpy.data.node_groups.new("DecalIsoGroup142", "ShaderNodeTree")
        decal_grp_tree["bp_projector_name"] = proj_empty.name
        decal_grp_tree.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
        dg_out = decal_grp_tree.nodes.new("NodeGroupOutput")
        tc_node = decal_grp_tree.nodes.new("ShaderNodeTexCoord")
        tc_node.object = proj_empty
        sep_xyz = decal_grp_tree.nodes.new("ShaderNodeSeparateXYZ")
        decal_grp_tree.links.new(tc_node.outputs["Object"], sep_xyz.inputs["Vector"])
        drv_val = decal_grp_tree.nodes.new("ShaderNodeValue")
        fc = drv_val.outputs[0].driver_add("default_value")
        dvar = fc.driver.variables.new()
        dvar.name = "mw03"
        dvar.type = "SINGLE_PROP"
        dvar.targets[0].id_type = "OBJECT"
        dvar.targets[0].id = proj_empty
        dvar.targets[0].data_path = "matrix_world[0][3]"
        fc.driver.expression = "mw03"
        comb_col = decal_grp_tree.nodes.new("ShaderNodeCombineColor")
        decal_grp_tree.links.new(sep_xyz.outputs["X"], comb_col.inputs["Red"])
        decal_grp_tree.links.new(drv_val.outputs["Value"], comb_col.inputs["Green"])
        decal_grp_tree.links.new(comb_col.outputs["Color"], dg_out.inputs["Color"])
        decal_grp_tree["stray_obj_id"] = hero_parent

        mat_decal_iso = bpy.data.materials.new("MatDecalIso142")
        dg_inst = mat_decal_iso.node_tree.nodes.new("ShaderNodeGroup")
        dg_inst.node_tree = decal_grp_tree
        mat_decal_iso.node_tree.links.new(
            dg_inst.outputs["Color"],
            mat_decal_iso.node_tree.nodes["Principled BSDF"].inputs["Base Color"],
        )
        entry142 = user_materials.save_user_material(
            mat_decal_iso,
            name="Decal Iso 142",
            render_thumbnail=False,
            context=bpy.context,
        )
        with bpy.data.libraries.load(str(entry142.blend_path), link=False) as (df, _dt):
            saved_objs = list(df.objects)
            saved_meshes = list(df.meshes)
        assert (
            "HeroParentForEmpty142" not in saved_objs
            and "GrandParent142" not in saved_objs
            and not saved_meshes
        ), f"Parent/grandparent leaked via Empty hierarchy: objs={saved_objs}, meshes={saved_meshes}"
        assert "SceneProjectorEmpty142" not in saved_objs, (
            f"Original live scene Empty leaked into .blend: {saved_objs}"
        )
        assert not any(o.name.endswith("_Proxy") for o in bpy.data.objects), "Temp proxy Empty leaked in scene!"

        # --- Bug #143: Switching packing formats clears stale prior baked maps ---
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(16.0, 0.0, 0.0))
        sw_obj = bpy.context.active_object
        sw_obj.name = "SwitchObj143"
        sw_mat = bpy.data.materials.new("SwitchMat143")
        sw_bsdf = sw_mat.node_tree.nodes["Principled BSDF"]
        sw_bsdf.inputs["Base Color"].default_value = (0.7, 0.3, 0.2, 1.0)
        sw_bsdf.inputs["Roughness"].default_value = 0.25
        sw_bsdf.inputs["Metallic"].default_value = 0.75
        sw_bsdf.inputs["Alpha"].default_value = 0.25
        sw_obj.data.materials.append(sw_mat)
        _select_only([sw_obj], sw_obj)

        # 1) Loose BLENDER_PBR -> standalone Alpha (0.25) + Roughness (0.25)
        _reset_bake_props(props)
        props.bake_auto_set = True
        sw143_dir = tmp_dir / "switch_143"
        props.bake_output_dir = str(sw143_dir)
        assert bpy.ops.bp.apply_bake_preset(preset="BLENDER_PBR") == {"FINISHED"}
        props.bake_make_normal = False
        assert baker.run_pbr_bake(bpy.context), props.baking_error
        b_sw_mat = sw_obj.active_material
        assert "bp_baked_file_Alpha" in b_sw_mat and "bp_baked_file_Roughness" in b_sw_mat

        # 2) Modify to 0.75 and switch to GLTF embedded Color.Alpha + ORM Roughness
        sw_bsdf.inputs["Alpha"].default_value = 0.75
        sw_bsdf.inputs["Roughness"].default_value = 0.75
        _reset_bake_props(props)
        props.bake_auto_set = True
        props.bake_output_dir = str(sw143_dir / "gltf")
        assert bpy.ops.bp.apply_bake_preset(preset="GLTF") == {"FINISHED"}
        props.bake_make_normal = False
        props.bake_make_emission = False
        assert baker.run_pbr_bake(bpy.context), props.baking_error
        assert "bp_baked_file_Alpha" not in b_sw_mat, "Stale standalone bp_baked_file_Alpha survived GLTF re-bake!"
        assert "bp_baked_file_Roughness" not in b_sw_mat, "Stale standalone bp_baked_file_Roughness survived GLTF ORM!"
        bsdf_gl = b_sw_mat.node_tree.nodes["Principled BSDF"]
        a_lk = bsdf_gl.inputs["Alpha"].links[0]
        c_lk = bsdf_gl.inputs["Base Color"].links[0]
        assert a_lk.from_node == c_lk.from_node and a_lk.from_socket.name == "Alpha", (
            "GLTF Alpha should come directly from embedded Base Color TexImage.Alpha!"
        )
        gl_col_arr, _ = _load_rgba(Path(bpy.path.abspath(c_lk.from_node.image.filepath_raw)), is_data=False)
        assert abs(gl_col_arr[:, :, 3].mean() - 0.75) < 0.04, f"Expected Color RGBA alpha ~0.75, got {gl_col_arr[:, :, 3].mean()}"
        r_lk = bsdf_gl.inputs["Roughness"].links[0]
        assert r_lk.from_node.type == "SEPARATE_COLOR" and r_lk.from_socket.name == "Green"
        orm_node_gl = r_lk.from_node.inputs["Color"].links[0].from_node
        assert "roughness" in orm_node_gl.image.name.lower()
        gl_orm_arr, _ = _load_rgba(Path(bpy.path.abspath(orm_node_gl.image.filepath_raw)), is_data=True)
        assert abs(gl_orm_arr[:, :, 1].mean() - 0.75) < 0.04, f"Expected ORM G ~0.75, got {gl_orm_arr[:, :, 1].mean()}"

        # 3) Re-bake loose Alpha + Roughness, then switch to UNITY_HDRP ORM packing (with B=alpha, A=smoothness, keeping prior Color)
        _reset_bake_props(props)
        props.bake_auto_set = True
        props.bake_output_dir = str(sw143_dir / "loose2")
        assert bpy.ops.bp.apply_bake_preset(preset="BLENDER_PBR") == {"FINISHED"}
        props.bake_make_normal = False
        assert baker.run_pbr_bake(bpy.context), props.baking_error
        assert "bp_baked_file_Roughness" in b_sw_mat and "bp_baked_file_Alpha" in b_sw_mat

        _reset_bake_props(props)
        props.bake_auto_set = True
        props.bake_output_dir = str(sw143_dir / "hdrp")
        assert bpy.ops.bp.apply_bake_preset(preset="UNITY_HDRP") == {"FINISHED"}
        props.bake_auto_detect_alpha = False
        props.bake_make_alpha = False
        props.bake_pack_alpha_in_color = False
        props.bake_blue_channel = "alpha"
        props.bake_make_normal = False
        props.bake_make_color = False  # Keep prior Color RGBA to verify ORM overrides Color.Alpha as well!
        assert baker.run_pbr_bake(bpy.context), props.baking_error
        assert "bp_baked_file_Roughness" not in b_sw_mat and "bp_baked_file_Alpha" not in b_sw_mat
        bsdf_hd = b_sw_mat.node_tree.nodes["Principled BSDF"]
        r_from = bsdf_hd.inputs["Roughness"].links[0].from_node
        assert r_from.type == "MATH" and "smoothness" in r_from.inputs[1].links[0].from_node.image.name.lower(), (
            "UNITY_HDRP Smoothness->Roughness did not replace stale standalone Roughness!"
        )
        a_from = bsdf_hd.inputs["Alpha"].links[0]
        assert a_from.from_node.type == "SEPARATE_COLOR" and a_from.from_socket.name == "Blue", (
            "UNITY_HDRP B=alpha channel did not override stale Color.Alpha!"
        )
        assert "alpha" in a_from.from_node.inputs["Color"].links[0].from_node.image.name.lower()

        # --- Bug #144: Group-wrapped shader bake + GROUP_INPUT shader mix + ADD_SHADER unsupported flagging ---
        ng_inner = bpy.data.node_groups.new("InnerShaderGrp144", "ShaderNodeTree")
        ng_inner.interface.new_socket("Base Mix Shader", in_out="INPUT", socket_type="NodeSocketShader")
        ng_inner.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
        ng_gi = ng_inner.nodes.new("NodeGroupInput")
        ng_go = ng_inner.nodes.new("NodeGroupOutput")
        inner_bsdf = ng_inner.nodes.new("ShaderNodeBsdfPrincipled")
        inner_bsdf.inputs["Base Color"].default_value = (0.1, 0.85, 0.2, 1.0)
        inner_bsdf.inputs["Roughness"].default_value = 0.25
        inner_bsdf.inputs["Metallic"].default_value = 0.80
        inner_bsdf.inputs["Alpha"].default_value = 0.50
        bump_val = ng_inner.nodes.new("ShaderNodeTexNoise")
        bump_val.inputs["Scale"].default_value = 12.0
        bump_n = ng_inner.nodes.new("ShaderNodeBump")
        bump_n.inputs["Strength"].default_value = 0.5
        ng_inner.links.new(bump_val.outputs["Fac"], bump_n.inputs["Height"])
        ng_inner.links.new(bump_n.outputs["Normal"], inner_bsdf.inputs["Normal"])
        ng_mix = ng_inner.nodes.new("ShaderNodeMixShader")
        ng_mix.inputs["Fac"].default_value = 0.5
        ng_inner.links.new(ng_gi.outputs["Base Mix Shader"], ng_mix.inputs[1])
        ng_inner.links.new(inner_bsdf.outputs["BSDF"], ng_mix.inputs[2])
        ng_inner.links.new(ng_mix.outputs["Shader"], ng_go.inputs["Shader"])

        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(18.0, 0.0, 0.0))
        grp_obj = bpy.context.active_object
        grp_obj.name = "GrpObj144"
        grp_mat = bpy.data.materials.new("GrpShaderMat144")
        grp_mat.node_tree.nodes.clear()
        g_out = grp_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
        outer_bsdf = grp_mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        outer_bsdf.inputs["Base Color"].default_value = (0.1, 0.85, 0.2, 1.0)
        outer_bsdf.inputs["Roughness"].default_value = 0.25
        outer_bsdf.inputs["Metallic"].default_value = 0.80
        outer_bsdf.inputs["Alpha"].default_value = 0.50
        grp_node = grp_mat.node_tree.nodes.new("ShaderNodeGroup")
        grp_node.node_tree = ng_inner
        grp_mat.node_tree.links.new(outer_bsdf.outputs["BSDF"], grp_node.inputs["Base Mix Shader"])
        grp_mat.node_tree.links.new(grp_node.outputs["Shader"], g_out.inputs["Surface"])
        grp_obj.data.materials.append(grp_mat)
        _select_only([grp_obj], grp_obj)

        feats144 = bake_presets.analyze_shader_export_features([grp_obj])
        assert feats144.has_alpha and not feats144.unsupported_shaders, (
            f"Supported Shader Group flagged incorrectly: {feats144}"
        )
        ng_count_before = len(bpy.data.node_groups)
        _reset_bake_props(props)
        props.bake_auto_set = True
        grp_dir = tmp_dir / "grp_bake_144"
        props.bake_output_dir = str(grp_dir)
        assert bpy.ops.bp.apply_bake_preset(preset="BLENDER_PBR") == {"FINISHED"}
        assert baker.run_pbr_bake(bpy.context), f"Group shader bake failed: {props.baking_error}"
        assert len(bpy.data.node_groups) == ng_count_before, "Temporary cloned NodeGroups leaked after bake!"
        g_col, _ = _load_rgba(grp_dir / "GrpObj144_Color.png", is_data=False)
        g_rgh, _ = _load_rgba(grp_dir / "GrpObj144_Roughness.png", is_data=True)
        g_alp, _ = _load_rgba(grp_dir / "GrpObj144_Alpha.png", is_data=True)
        assert g_col[:, :, 1].mean() > 0.85 and abs(g_col[:, :, 0].mean() - 0.349) < 0.04, (
            f"Bad group Color: {g_col[0, 0, :3]}"
        )
        assert abs(g_rgh[:, :, 0].mean() - 0.25) < 0.05
        assert abs(g_alp[:, :, 0].mean() - 0.50) < 0.05
        assert (grp_dir / "GrpObj144_Normal.png").exists()

        # Unsupported shader flagging (ADD_SHADER) in detector + UI
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(20.0, 0.0, 0.0))
        add_obj = bpy.context.active_object
        add_mat = bpy.data.materials.new("AddShaderMat144")
        add_mat.node_tree.nodes.clear()
        a_out = add_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
        a_sh = add_mat.node_tree.nodes.new("ShaderNodeAddShader")
        a_b1 = add_mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        a_b2 = add_mat.node_tree.nodes.new("ShaderNodeEmission")
        add_mat.node_tree.links.new(a_b1.outputs["BSDF"], a_sh.inputs[0])
        add_mat.node_tree.links.new(a_b2.outputs["Emission"], a_sh.inputs[1])
        add_mat.node_tree.links.new(a_sh.outputs["Shader"], a_out.inputs["Surface"])
        add_obj.data.materials.append(add_mat)
        _select_only([add_obj], add_obj)
        feats_add = bake_presets.analyze_shader_export_features([add_obj])
        assert any("ADD_SHADER" in s for s in feats_add.unsupported_shaders), (
            f"Expected ADD_SHADER in unsupported_shaders, got {feats_add}"
        )
        p_seen2, o_seen2, l_seen2 = [], [], []
        view3d_panels.BP_PT_View3DBaker.draw(SimpleNamespace(layout=_RecLayout(p_seen2, o_seen2, l_seen2)), bpy.context)
        assert any("Unsupported for bake:" in txt for txt in l_seen2), (
            f"Expected UI warning for ADD_SHADER, labels={l_seen2}"
        )
        print("[PASS] Regressions #137, #138, #140, #141, #142, #143, #144 verified!")
    finally:
        user_materials.get_addon_preferences = orig_get_prefs
        user_materials.invalidate_user_material_cache()


def _test_baker_panel_refactor_and_cache(tmp_dir: Path) -> None:
    """Verify bake_presets signature cache, auto-managed controls, output preview, and pre-flight readiness."""
    from blend_painter_3d.core import bake_presets
    from blend_painter_3d.core.context_utils import get_scene_props
    from blend_painter_3d.ui import view3d_panels

    props = get_scene_props(bpy.context)
    assert props is not None

    # 1. Cache hit & live invalidation across GROUP / Value / ValToRGB / mute / link edits
    ng = bpy.data.node_groups.new("CachePanelTestGrp", "ShaderNodeTree")
    ng.interface.new_socket("Tint", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    ng_in = ng.nodes.new("NodeGroupInput")
    ng_out = ng.nodes.new("NodeGroupOutput")
    ng_bsdf = ng.nodes.new("ShaderNodeBsdfPrincipled")
    ng_ramp = ng.nodes.new("ShaderNodeValToRGB")
    ng_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    ng_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    ng.links.new(ng_in.outputs["Tint"], ng_ramp.inputs["Fac"])
    ng.links.new(ng_ramp.outputs["Color"], ng_bsdf.inputs["Alpha"])
    ng.links.new(ng_bsdf.outputs["BSDF"], ng_out.inputs["Shader"])

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(24.0, 0.0, 0.0))
    c_obj = bpy.context.active_object
    c_obj.name = "CachePanelObj"
    c_mat = bpy.data.materials.new("CachePanelMat")
    c_mat.node_tree.nodes.clear()
    c_out = c_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    c_tr = c_mat.node_tree.nodes.new("ShaderNodeBsdfTransparent")
    c_mix = c_mat.node_tree.nodes.new("ShaderNodeMixShader")
    c_fac_val = c_mat.node_tree.nodes.new("ShaderNodeValue")
    c_fac_val.outputs[0].default_value = 0.0
    c_grp = c_mat.node_tree.nodes.new("ShaderNodeGroup")
    c_grp.node_tree = ng
    c_mat.node_tree.links.new(c_fac_val.outputs["Value"], c_mix.inputs[0])
    c_mat.node_tree.links.new(c_grp.outputs["Shader"], c_mix.inputs[1])
    c_mat.node_tree.links.new(c_tr.outputs["BSDF"], c_mix.inputs[2])
    c_mat.node_tree.links.new(c_mix.outputs["Shader"], c_out.inputs["Surface"])
    c_obj.data.materials.append(c_mat)

    bake_presets.invalidate_cache()
    f0 = bake_presets.analyze_material_export_features(c_mat)
    assert not f0.has_alpha
    hits_before = bake_presets._CACHE_HITS
    assert bake_presets.analyze_material_export_features(c_mat) == f0
    assert bake_presets.analyze_material_export_features(c_mat) == f0
    assert bake_presets._CACHE_HITS == hits_before + 2, "Expected 2 cache hits on unchanged graph!"

    # ColorRamp stop edit inside child group invalidates cache immediately
    ng_ramp.color_ramp.elements[0].color = (0.3, 0.3, 0.3, 1.0)
    f1 = bake_presets.analyze_material_export_features(c_mat)
    assert f1.has_alpha, "Cache failed to invalidate on child group ColorRamp stop edit!"

    # Restore opaque ColorRamp -> mute group -> invalidate cleanly
    ng_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    assert not bake_presets.analyze_material_export_features(c_mat).has_alpha
    c_fac_val.outputs[0].default_value = 1.0  # Mixes Transparent branch
    assert bake_presets.analyze_material_export_features(c_mat).has_alpha, "Cache missed Value node change!"
    c_fac_val.outputs[0].default_value = 0.0
    assert not bake_presets.analyze_material_export_features(c_mat).has_alpha

    # Muting active Alpha shader group -> disables group branch immediately; unmuting restores Alpha
    ng_ramp.color_ramp.elements[0].color = (0.3, 0.3, 0.3, 1.0)
    assert bake_presets.analyze_material_export_features(c_mat).has_alpha
    c_grp.mute = True
    assert not bake_presets.analyze_material_export_features(c_mat).has_alpha, "Cache missed c_grp.mute=True!"
    c_grp.mute = False
    assert bake_presets.analyze_material_export_features(c_mat).has_alpha, "Cache missed c_grp.mute=False!"
    ng_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    assert not bake_presets.analyze_material_export_features(c_mat).has_alpha

    # Removing link on MixShader Fac -> changes constant branch immediately
    c_mat.node_tree.links.remove(c_fac_val.outputs["Value"].links[0])
    c_mix.inputs[0].default_value = 1.0
    assert bake_presets.analyze_material_export_features(c_mat).has_alpha, "Cache missed link removal!"
    c_mix.inputs[0].default_value = 0.0

    # 2. Auto-Managed Preset controls & Output Preview verification
    ng_bsdf.inputs["Emission Color"].default_value = (0.2, 0.8, 1.0, 1.0)
    ng_bsdf.inputs["Emission Strength"].default_value = 1.5
    ng_ramp.color_ramp.elements[0].color = (0.4, 0.4, 0.4, 1.0)

    def _draw_baker():
        p, o, l, oe, oa, la = [], [], [], {}, {}, []
        view3d_panels.BP_PT_View3DBaker.draw(
            SimpleNamespace(layout=_RecLayout(p, o, l, ops_enabled=oe, ops_active=oa, labels_alert=la)),
            bpy.context,
        )
        return p, o, l, oe, oa, la

    _select_only([c_obj], c_obj)
    _reset_bake_props(props)
    props.bake_output_dir = str(tmp_dir / "panel_out")
    assert bpy.ops.bp.apply_bake_preset(preset="UNREAL") == {"FINISHED"}

    p, o, l, oe, _oa, la = _draw_baker()
    assert "Auto-Managed by Preset" in l
    assert "Alpha: ON (RGBA)" in l and "Emission: ON" in l
    assert "bake_make_alpha" not in p and "bake_make_emission" not in p, (
        "Auto-managed preset must hide manual Alpha/Emission toggles!"
    )
    assert oe.get("bp.bake_pbr") == [True], f"Expected Bake button enabled when ready, got {oe}"
    assert any(txt.startswith("Will Export (256px PNG):") for txt in l), f"Missing export header in {l}"
    assert "- Color (RGBA)" in l and "- Normal (DX)" in l and "- ORM [R:AO G:Rough B:Metal]" in l, (
        f"Missing expected Will Export outputs in {l}"
    )
    assert not any(is_al for _txt, is_al in la), f"Unexpected alert labels when ready: {la}"

    # Turning off Auto-Detect restores editable Alpha/Emission toggles + pack toggle
    props.bake_auto_detect_alpha = False
    p_man, _o, l_man, _oe, _oa, _la = _draw_baker()
    assert "Auto-Managed by Preset" not in l_man
    assert "bake_make_alpha" in p_man and "bake_make_emission" in p_man and "bake_pack_alpha_in_color" in p_man

    # 3. Pre-flight Readiness: unsaved .blend + relative //Textures, missing UV, missing material, ADD_SHADER
    props.bake_auto_detect_alpha = True
    props.bake_output_dir = "//Textures"
    if not bpy.data.filepath:
        _p, _o, l_rel, oe_rel, _oa, la_rel = _draw_baker()
        assert oe_rel.get("bp.bake_pbr") == [False], "Bake must disable on unsaved //Textures!"
        assert any("Save .blend first" in txt and is_al for txt, is_al in la_rel), f"Missing alert: {la_rel}"

    props.bake_output_dir = str(tmp_dir / "panel_out")
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(26.0, 0.0, 0.0))
    no_uv_obj = bpy.context.active_object
    no_uv_obj.name = "NoUVPanelObj"
    while no_uv_obj.data.uv_layers:
        no_uv_obj.data.uv_layers.remove(no_uv_obj.data.uv_layers[0])
    no_uv_obj.data.materials.append(c_mat)
    _select_only([no_uv_obj], no_uv_obj)
    _p, _o, _l, oe_uv, _oa, la_uv = _draw_baker()
    assert oe_uv.get("bp.bake_pbr") == [False]
    assert any("has no UV map" in txt and is_al for txt, is_al in la_uv), f"Missing no-UV alert: {la_uv}"

    no_uv_obj.data.uv_layers.new(name="UVMap")
    no_uv_obj.data.materials.clear()
    _p, _o, _l, oe_nomat, _oa, la_nomat = _draw_baker()
    assert oe_nomat.get("bp.bake_pbr") == [False]
    joined_nomat = " ".join(txt for txt, is_al in la_nomat if is_al)
    assert "has no material assigned" in joined_nomat, f"Missing no-mat alert: {la_nomat}"

    # Unsupported shader (ADD_SHADER) disables Bake button with wrapped alert
    bad_sh_mat = bpy.data.materials.new("PanelAddShaderMat")
    bad_sh_mat.node_tree.nodes.clear()
    b_out = bad_sh_mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    b_add = bad_sh_mat.node_tree.nodes.new("ShaderNodeAddShader")
    b_p = bad_sh_mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    b_e = bad_sh_mat.node_tree.nodes.new("ShaderNodeEmission")
    bad_sh_mat.node_tree.links.new(b_p.outputs["BSDF"], b_add.inputs[0])
    bad_sh_mat.node_tree.links.new(b_e.outputs["Emission"], b_add.inputs[1])
    bad_sh_mat.node_tree.links.new(b_add.outputs["Shader"], b_out.inputs["Surface"])
    no_uv_obj.data.materials.append(bad_sh_mat)
    _p, _o, _l, oe_add, _oa, la_add = _draw_baker()
    assert oe_add.get("bp.bake_pbr") == [False]
    joined_add = " ".join(txt for txt, is_al in la_add if is_al)
    assert "Unsupported shader for bake:" in joined_add, f"Missing ADD_SHADER alert: {la_add}"

    # Restore valid object -> ready flips cleanly back to True
    _select_only([c_obj], c_obj)
    _p, _o, _l, oe_ok, _oa, la_ok = _draw_baker()
    assert oe_ok.get("bp.bake_pbr") == [True] and not any(is_al for _t, is_al in la_ok)

    # Bug #147: ColorRamp interpolation, MIX blend_type/clamp_factor & HUE_SAT defaults invalidate cache
    from blend_painter_3d.core import baker as _baker147

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(30.0, 0.0, 0.0))
    obj147 = bpy.context.active_object
    obj147.name = "Obj147CacheRamp"
    mat147 = bpy.data.materials.new("Mat147CacheRamp")
    nt147 = mat147.node_tree
    nt147.nodes.clear()
    out147 = nt147.nodes.new("ShaderNodeOutputMaterial")
    bsdf147 = nt147.nodes.new("ShaderNodeBsdfPrincipled")
    ramp147 = nt147.nodes.new("ShaderNodeValToRGB")
    ramp147.inputs["Fac"].default_value = 0.5
    ramp147.color_ramp.elements[0].position = 0.0
    ramp147.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    ramp147.color_ramp.elements[1].position = 1.0
    ramp147.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    ramp147.color_ramp.interpolation = "CONSTANT"
    nt147.links.new(ramp147.outputs["Color"], bsdf147.inputs["Alpha"])
    nt147.links.new(bsdf147.outputs["BSDF"], out147.inputs["Surface"])
    obj147.data.materials.append(mat147)

    # 1. Exact #147 reproducer: CONSTANT -> Color (RGB, ct=2) -> switch to LINEAR -> Color (RGBA, alpha~0.50)
    _select_only([obj147], obj147)
    _reset_bake_props(props)
    props.map_size = "256"
    props.bake_output_dir = str(tmp_dir / "reg147_out")
    bake_presets.invalidate_cache()
    assert bpy.ops.bp.apply_bake_preset(preset="UNREAL") == {"FINISHED"}

    f147_const = bake_presets.analyze_material_export_features(mat147)
    assert not f147_const.has_alpha, f"Bug #147: CONSTANT Fac=0.5 should evaluate white/opaque, got {f147_const}"
    _p, _o, l_const, _oe, _oa, _la = _draw_baker()
    assert "- Color (RGB)" in l_const and "- Color (RGBA)" not in l_const, (
        f"Bug #147: expected Color (RGB) preview on CONSTANT ramp, got {l_const}"
    )
    assert _baker147.run_pbr_bake(bpy.context), f"Bug #147 CONSTANT bake failed: {props.baking_error}"
    _arr_const, ct_const = _load_rgba(tmp_dir / "reg147_out" / "Obj147CacheRamp_Color.png", is_data=False)
    assert ct_const == 2, f"Expected RGB PNG (ct=2) for CONSTANT ramp, got ct={ct_const}"

    # Switch ONLY ColorRamp interpolation to LINEAR WITHOUT invalidate_cache(): preview + bake update immediately
    hits_before_interp = bake_presets._CACHE_HITS
    ramp147.color_ramp.interpolation = "LINEAR"
    f147_lin = bake_presets.analyze_material_export_features(mat147)
    assert bake_presets._CACHE_HITS == hits_before_interp, (
        "Bug #147: ColorRamp.interpolation change hit stale feature cache!"
    )
    assert f147_lin.has_alpha, "Bug #147: LINEAR Fac=0.5 must detect Alpha=0.5!"
    _p, _o, l_lin, _oe, _oa, _la = _draw_baker()
    assert "- Color (RGBA)" in l_lin, f"Bug #147: preview failed to update to Color (RGBA): {l_lin}"
    assert bpy.ops.bp.apply_bake_preset(preset="UNREAL") == {"FINISHED"}
    assert _baker147.run_pbr_bake(bpy.context), f"Bug #147 LINEAR bake failed: {props.baking_error}"
    arr_lin, ct_lin = _load_rgba(tmp_dir / "reg147_out" / "Obj147CacheRamp_Color.png", is_data=False)
    assert ct_lin == 6 and abs(float(arr_lin[:, :, 3].mean()) - 0.5) < 0.03, (
        f"Expected LINEAR ramp RGBA alpha ~0.5, got ct={ct_lin}, mean={arr_lin[:, :, 3].mean():.3f}"
    )

    # 2. MIX blend_type/clamp_factor & HUE_SAT unlinked defaults also invalidate feature cache immediately
    mix147 = nt147.nodes.new("ShaderNodeMix")
    mix147.data_type = "RGBA"
    mix147.blend_type = "MIX"
    mix147.inputs[0].default_value = 0.5
    mix147.inputs["A"].default_value = (1.0, 1.0, 1.0, 1.0)
    mix147.inputs["B"].default_value = (0.5, 0.5, 0.5, 1.0)
    huesat147 = nt147.nodes.new("ShaderNodeHueSaturation")
    huesat147.inputs["Saturation"].default_value = 1.0
    nt147.links.new(ramp147.outputs["Color"], mix147.inputs["A"])
    nt147.links.new(mix147.outputs["Result"], huesat147.inputs["Color"])
    nt147.links.new(huesat147.outputs["Color"], bsdf147.inputs["Alpha"])

    bake_presets.analyze_material_export_features(mat147)
    hits_before_mix = bake_presets._CACHE_HITS
    mix147.blend_type = "MULTIPLY"
    bake_presets.analyze_material_export_features(mat147)
    assert bake_presets._CACHE_HITS == hits_before_mix, (
        "Bug #147: ShaderNodeMix.blend_type change hit stale feature cache!"
    )
    hits_before_clamp = bake_presets._CACHE_HITS
    mix147.clamp_factor = not mix147.clamp_factor
    bake_presets.analyze_material_export_features(mat147)
    assert bake_presets._CACHE_HITS == hits_before_clamp, (
        "Bug #147: ShaderNodeMix.clamp_factor change hit stale feature cache!"
    )
    hits_before_hs = bake_presets._CACHE_HITS
    huesat147.inputs["Saturation"].default_value = 0.0
    bake_presets.analyze_material_export_features(mat147)
    assert bake_presets._CACHE_HITS == hits_before_hs, (
        "Bug #147: ShaderNodeHueSaturation Saturation change hit stale feature cache!"
    )

    print("[PASS] Baker Panel refactor (native panels, auto-managed UI, Will Export preview, pre-flight readiness & signature cache) verified!")


def _test_audit_fixes_and_ui_polish(tmp_dir: Path) -> None:
    """Verify proactive P1/P2 audit fixes, UI/workflow polish, and Preference bake defaults."""
    from blend_painter_3d.core import bake_presets, baker, decal_engine, paint_masks, user_materials
    from blend_painter_3d.core.context_utils import (
        ensure_material_node_tree,
        get_addon_preferences,
        get_node_by_type,
        get_scene_props,
    )
    from blend_painter_3d.ui import common as bp_ui_common, shader_panels, view3d_panels

    def _sel(target_objs, active):
        for o in bpy.context.selected_objects:
            o.select_set(False)
        for o in target_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = active

    props = get_scene_props(bpy.context)
    assert props is not None

    audit_lib = tmp_dir / "audit_user_lib"
    orig_get_prefs = user_materials.get_addon_preferences
    user_materials.get_addon_preferences = lambda _ctx=None: SimpleNamespace(user_materials_dir=str(audit_lib))
    user_materials.invalidate_user_material_cache()
    try:
        # 1. Audit 1-1: Unsaved clean generated TILED UDIM image survives save_user_material + thumb render
        live_u = bpy.data.images.new("LiveCleanGenUDIM", width=128, height=128, alpha=True, tiled=True)
        live_u.colorspace_settings.name = "Non-Color"
        live_u.filepath_raw = ""
        with bpy.context.temp_override(edit_image=live_u):
            bpy.ops.image.tile_add(
                number=1002,
                count=1,
                label="",
                fill=True,
                color=(0.5, 0.5, 0.5, 1.0),
                generated_type="BLANK",
                width=128,
                height=128,
                float=False,
                alpha=True,
            )
        mat_ulive = bpy.data.materials.new("LiveUDIMSaveMat")
        nt_ul = ensure_material_node_tree(mat_ulive)
        tx_ul = nt_ul.nodes.new("ShaderNodeTexImage")
        tx_ul.image = live_u
        nt_ul.links.new(tx_ul.outputs["Color"], get_node_by_type(nt_ul.nodes, "BSDF_PRINCIPLED").inputs["Base Color"])

        entry_ul = user_materials.save_user_material(
            mat_ulive,
            name="Live Gen UDIM",
            pack_textures=True,
            render_thumbnail=True,
            context=bpy.context,
        )
        assert live_u.size[:] == (128, 128) and live_u.has_data, (
            f"Audit 1-1: live TILED image broken after save: size={live_u.size[:]}, has_data={live_u.has_data}"
        )
        assert live_u.filepath_raw == "", f"Audit 1-1: live filepath_raw leaked: {live_u.filepath_raw}"
        appended_ul = user_materials.load_user_material(entry_ul.slug, context=bpy.context, mode="APPEND")
        assert appended_ul is not None
        app_ti = next(n.image for n in appended_ul.node_tree.nodes if n.type == "TEX_IMAGE")
        assert app_ti.source == "TILED" and len(app_ti.packed_files) == 2

        # 2. Audit 1-2a: Saving during active Paint Mask Preview exports restored BSDF while keeping live preview
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(40.0, 0.0, 0.0))
        ps_obj = bpy.context.active_object
        ps_obj.name = "AuditPaintSaveObj"
        ps_mat = bpy.data.materials.new("AuditPaintSaveMat")
        ps_nt = ensure_material_node_tree(ps_mat)
        ps_bsdf = get_node_by_type(ps_nt.nodes, "BSDF_PRINCIPLED")
        ps_bsdf.inputs["Base Color"].default_value = (0.15, 0.45, 0.90, 1.0)
        ps_obj.data.materials.append(ps_mat)
        _sel([ps_obj], ps_obj)

        props.udim_paint_size = "256"
        res_pm = bpy.ops.bp.new_painted_mask(option="Painted Mask")
        assert res_pm == {"FINISHED"}, f"Failed to start Paint Mask preview: {res_pm}"
        try:
            assert ps_obj.mode == "TEXTURE_PAINT"
            assert bool(ps_mat.get("bp_paint_prev_active")), "Expected active paint mask preview state"

            entry_ps = user_materials.save_user_material(
                ps_mat,
                name="Saved During Paint Preview",
                render_thumbnail=True,
                context=bpy.context,
            )
            assert bool(ps_mat.get("bp_paint_prev_active")), "Live material paint preview interrupted by save!"
            loaded_ps = user_materials.load_user_material(entry_ps.slug, context=bpy.context, mode="APPEND")
            assert loaded_ps is not None and not loaded_ps.get("bp_paint_prev_active")
            l_out = get_node_by_type(loaded_ps.node_tree.nodes, "OUTPUT_MATERIAL")
            assert l_out.inputs["Surface"].is_linked and l_out.inputs["Surface"].links[0].from_node.type == "BSDF_PRINCIPLED", (
                "Audit 1-2a: exported material saved temporary Painted Mask preview instead of Principled BSDF!"
            )
        finally:
            if ps_obj.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            paint_masks.restore_paint_preview(ps_mat)

        # 3. Audit 1-2b: Loading Decal material links appended proxy Empty to BP_Decals & select_decal_empty works
        src_emp = bpy.data.objects.new("AuditSavedDecalEmpty", None)
        bpy.context.scene.collection.objects.link(src_emp)
        d_grp = bpy.data.node_groups.new("AuditSavedDecalGrp", "ShaderNodeTree")
        d_grp["bp_is_decal"] = True
        d_grp["bp_projector_name"] = src_emp.name
        d_grp.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
        dg_out = d_grp.nodes.new("NodeGroupOutput")
        tc_n = d_grp.nodes.new("ShaderNodeTexCoord")
        tc_n.object = src_emp
        d_grp.links.new(tc_n.outputs["Object"], dg_out.inputs["Color"])
        mat_d_src = bpy.data.materials.new("AuditDecalSrcMat")
        nt_d = ensure_material_node_tree(mat_d_src)
        dn_inst = nt_d.nodes.new("ShaderNodeGroup")
        dn_inst.node_tree = d_grp
        nt_d.links.new(dn_inst.outputs["Color"], get_node_by_type(nt_d.nodes, "BSDF_PRINCIPLED").inputs["Base Color"])

        entry_dec = user_materials.save_user_material(
            mat_d_src,
            name="Audit Decal Link",
            render_thumbnail=False,
            context=bpy.context,
        )
        bpy.data.materials.remove(mat_d_src, do_unlink=True)
        bpy.data.node_groups.remove(d_grp, do_unlink=True)
        bpy.data.objects.remove(src_emp, do_unlink=True)

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(44.0, 0.0, 0.0))
        rx_obj = bpy.context.active_object
        rx_obj.name = "AuditDecalReceiver"
        _sel([rx_obj], rx_obj)
        loaded_dec = user_materials.load_user_material(entry_dec.slug, context=bpy.context, mode="ASSIGN")
        assert loaded_dec is not None
        loaded_d_node = next(n for n in loaded_dec.node_tree.nodes if n.type == "GROUP" and n.node_tree.get("bp_is_decal"))
        proxy_emp = decal_engine.get_decal_projector(loaded_d_node)
        assert proxy_emp is not None and proxy_emp.type == "EMPTY"
        decal_col = bpy.data.collections.get("BP_Decals")
        assert decal_col is not None and proxy_emp.name in decal_col.objects, (
            "Audit 1-2b: loaded decal Empty not linked to BP_Decals collection!"
        )
        assert proxy_emp.name in bpy.context.view_layer.objects
        loaded_dec.node_tree.nodes.active = loaded_d_node
        assert bpy.ops.bp.select_decal_empty(node_name=loaded_d_node.name) == {"FINISHED"}
        assert bpy.context.active_object == proxy_emp

        # 4. Audit 1-3: Math & Map Range mode / socket edits invalidate _FEATURE_CACHE immediately
        mat_msig = bpy.data.materials.new("AuditMathSigMat")
        nt_ms = ensure_material_node_tree(mat_msig)
        bsdf_ms = get_node_by_type(nt_ms.nodes, "BSDF_PRINCIPLED")
        v_ms = nt_ms.nodes.new("ShaderNodeValue")
        v_ms.outputs[0].default_value = 0.8
        math_ms = nt_ms.nodes.new("ShaderNodeMath")
        math_ms.operation = "GREATER_THAN"
        math_ms.inputs[1].default_value = 0.5
        mr_ms = nt_ms.nodes.new("ShaderNodeMapRange")
        mr_ms.interpolation_type = "LINEAR"
        nt_ms.links.new(v_ms.outputs[0], math_ms.inputs[0])
        nt_ms.links.new(math_ms.outputs[0], mr_ms.inputs["Value"])
        nt_ms.links.new(mr_ms.outputs["Result"], bsdf_ms.inputs["Alpha"])

        bake_presets.invalidate_cache()
        f_m0 = bake_presets.analyze_material_export_features(mat_msig)
        hits_m = bake_presets._CACHE_HITS
        assert bake_presets.analyze_material_export_features(mat_msig) == f_m0
        assert bake_presets._CACHE_HITS == hits_m + 1

        for mut_fn, label_m in (
            (lambda: setattr(math_ms, "operation", "LESS_THAN"), "Math.operation"),
            (lambda: setattr(math_ms, "use_clamp", not math_ms.use_clamp), "Math.use_clamp"),
            (lambda: setattr(mr_ms, "interpolation_type", "STEPPED"), "MapRange.interpolation_type"),
            (lambda: setattr(mr_ms.inputs["From Max"], "default_value", 2.5), "MapRange.FromMax"),
        ):
            before_h = bake_presets._CACHE_HITS
            mut_fn()
            bake_presets.analyze_material_export_features(mat_msig)
            assert bake_presets._CACHE_HITS == before_h, f"Audit 1-3: stale cache hit after mutating {label_m}!"

        # 5. UI Polish: Saved Materials overwrite prefill & tags display
        tag_mat = bpy.data.materials.new("TaggedPrefillMat")
        ensure_material_node_tree(tag_mat)
        entry_t0 = user_materials.save_user_material(
            tag_mat,
            name="TaggedPrefillMat",
            category="METAL",
            tags="scratched, hero",
            render_thumbnail=False,
            context=bpy.context,
        )
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(48.0, 0.0, 0.0))
        tag_obj = bpy.context.active_object
        tag_obj.name = "AuditTagObj"
        tag_obj.data.materials.append(tag_mat)
        _sel([tag_obj], tag_obj)

        # Invoke overwrite via invoke() without overriding category/tags -> prefill preserves METAL & tags
        from blend_painter_3d.operators import user_material_ops

        op_reports = []
        op_stub = SimpleNamespace(
            mat_name="",
            category="GENERAL",
            tags="",
            pack_textures=True,
            overwrite=True,
            properties=SimpleNamespace(is_property_set=lambda _k: False),
            report=lambda level, msg: op_reports.append((set(level), str(msg))),
        )
        op_stub.execute = lambda ctx: user_material_ops.BP_OT_SaveUserMaterial.execute(op_stub, ctx)
        res_inv = user_material_ops.BP_OT_SaveUserMaterial.invoke(op_stub, bpy.context, None)
        assert res_inv == {"FINISHED"}, f"A-1 invoke overwrite failed: {res_inv}, reports={op_reports}"
        assert op_stub.category == "METAL" and op_stub.tags == "scratched, hero", (
            f"A-1 prefill did not populate operator fields: cat={op_stub.category}, tags={op_stub.tags!r}"
        )
        entry_t1 = user_materials.get_user_material_entry(entry_t0.slug, context=bpy.context)
        assert entry_t1 is not None and entry_t1.category == "METAL" and entry_t1.tags == ("scratched", "hero"), (
            f"A-1 prefill lost existing metadata: {entry_t1}"
        )
        p_ui, o_ui, l_ui = [], [], []
        props.user_mat_active_item = entry_t0.slug
        bp_ui_common.draw_user_materials_ui(_RecLayout(p_ui, o_ui, l_ui), bpy.context)
        assert "Tags: scratched, hero" in l_ui, f"A-1 missing tags line in UI: {l_ui}"

        # 6. UI Polish A-2, B-1 & A-3: Baker toggle status, Open Output Folder, Decal & Shader Mask parity
        _reset_bake_props(props)
        bake_out_a2 = tmp_dir / "ui_polish_bake"
        props.bake_output_dir = str(bake_out_a2)
        props.bake_make_color = True
        props.bake_auto_set = True

        assert baker.get_baked_toggle_status(tag_obj) == (False, False)
        pb, ob, lb, oeb, _oab, _lab = [], [], [], {}, {}, []
        view3d_panels.BP_PT_View3DBaker.draw(
            SimpleNamespace(layout=_RecLayout(pb, ob, lb, ops_enabled=oeb)),
            bpy.context,
        )
        assert "bp.open_bake_output_folder" in ob
        assert oeb.get("bp.toggle_baked_material") == [False], f"Toggle must disable before first bake: {oeb}"
        assert bpy.ops.bp.open_bake_output_folder() == {"FINISHED"} and bake_out_a2.is_dir()

        assert baker.run_pbr_bake(bpy.context), f"UI polish bake failed: {props.baking_error}"
        assert baker.get_baked_toggle_status(tag_obj) == (True, True)
        baker.toggle_baked_material(bpy.context, tag_obj)
        assert baker.get_baked_toggle_status(tag_obj) == (True, False)

        pd, od, ld = [], [], []
        view3d_panels.BP_PT_View3DDecals.draw(SimpleNamespace(layout=_RecLayout(pd, od, ld)), bpy.context)
        assert "bp.new_decal" in od and "bp.sync_decals" in od

        pg, og, lg = [], [], []
        shader_panels.BP_PT_ShaderGeoMasks.draw(SimpleNamespace(layout=_RecLayout(pg, og, lg)), bpy.context)
        assert "bp.new_painted_mask" in og and "bp.edit_painted_mask" in og

        # 7. B-2: Preferences Default Resolution inherits into new scenes
        real_prefs = get_addon_preferences(bpy.context)
        if real_prefs is not None:
            old_res = real_prefs.default_map_size
            sc_pref = None
            try:
                real_prefs.default_map_size = "4096"
                sc_pref = bpy.data.scenes.new("AuditPrefResScene")
                assert sc_pref.bp_props.map_size == "4096", (
                    f"B-2: expected inherited default_map_size='4096', got {sc_pref.bp_props.map_size}"
                )
            finally:
                real_prefs.default_map_size = old_res
                if sc_pref is not None and sc_pref.name in bpy.data.scenes:
                    bpy.data.scenes.remove(sc_pref)

        # 8. Step 5 UI & Audit regressions:
        # 8a. ShaderQuickTools Material Decals header toggles HIDE_OFF / HIDE_ON with BP_Decals.hide_viewport
        _sel([rx_obj], rx_obj)
        decal_col = bpy.data.collections.get("BP_Decals")
        assert decal_col is not None
        prev_hide_vp = decal_col.hide_viewport
        try:
            decal_col.hide_viewport = False
            oi_vis = []
            shader_panels.BP_PT_ShaderQuickTools.draw(
                SimpleNamespace(layout=_RecLayout([], [], [], op_icons=oi_vis)),
                SimpleNamespace(active_object=rx_obj, scene=bpy.context.scene, space_data=None),
            )
            hdr_icons_vis = [ico for op_id, ico in oi_vis if op_id == "bp.toggle_decal_visibility"]
            assert hdr_icons_vis and hdr_icons_vis[0] == "HIDE_OFF", (
                f"Expected HIDE_OFF when BP_Decals visible, got {hdr_icons_vis}"
            )

            decal_col.hide_viewport = True
            oi_hid = []
            shader_panels.BP_PT_ShaderQuickTools.draw(
                SimpleNamespace(layout=_RecLayout([], [], [], op_icons=oi_hid)),
                SimpleNamespace(active_object=rx_obj, scene=bpy.context.scene, space_data=None),
            )
            hdr_icons_hid = [ico for op_id, ico in oi_hid if op_id == "bp.toggle_decal_visibility"]
            assert hdr_icons_hid and hdr_icons_hid[0] == "HIDE_ON", (
                f"Expected HIDE_ON when BP_Decals hidden, got {hdr_icons_hid}"
            )
        finally:
            decal_col.hide_viewport = prev_hide_vp
            _sel([tag_obj], tag_obj)

        # 8b. BP_OT_SaveUserMaterial.draw shows overwrite info label on matching name
        sp_d, so_d, sl_d = [], [], []
        save_draw_stub = SimpleNamespace(
            layout=_RecLayout(sp_d, so_d, sl_d),
            mat_name="TaggedPrefillMat",
            category="METAL",
            tags="scratched, hero",
            pack_textures=True,
            overwrite=True,
        )
        user_material_ops.BP_OT_SaveUserMaterial.draw(save_draw_stub, bpy.context)
        assert "Will overwrite existing saved material" in sl_d, f"Missing overwrite info label: {sl_d}"
        save_draw_stub.overwrite = False
        sl_d.clear()
        user_material_ops.BP_OT_SaveUserMaterial.draw(save_draw_stub, bpy.context)
        assert "Name exists: will save as a new copy" in sl_d, f"Missing non-overwrite info label: {sl_d}"

        # 8c. BP_OT_DeleteUserMaterial confirmation args include target material name and valid icon
        del_kw = user_material_ops._build_delete_confirm_kwargs(entry_t0.slug, bpy.context)
        assert del_kw["title"] == "Delete Saved Material"
        assert "TaggedPrefillMat" in del_kw["message"]
        assert del_kw["confirm_text"] == "Delete"
        assert del_kw["icon"] == "ERROR"

        # 8d. invalidate_user_material_cache() releases previews cleanly after external .png deletion
        assert entry_ps.thumb_path.is_file()
        user_materials._get_user_mat_icon_id(entry_ps)
        assert user_materials._user_mat_previews is not None and entry_ps.slug in user_materials._user_mat_previews
        entry_ps.thumb_path.unlink()
        user_materials.invalidate_user_material_cache()
        assert user_materials._user_mat_previews is None
        user_materials.scan_user_materials(bpy.context, force=True)
        assert user_materials._get_user_mat_icon_id(entry_ps) == 0
        assert entry_ps.slug in user_materials._missing_thumb_slugs
        assert user_materials._user_mat_previews is None or entry_ps.slug not in user_materials._user_mat_previews

        # 9. Codex P1 #153 & P2 #151/#152 regressions:
        # 9a. #153 (P1): Missing external PNG or missing UDIM tile during Pack Textures overwrite preserves valid old save byte-for-byte
        ext_src_153 = tmp_dir / "tex_153.png"
        im153_tmp = bpy.data.images.new("__src153", 8, 8, alpha=True)
        im153_tmp.pixels.foreach_set([c for _ in range(64) for c in (0.9, 0.2, 0.1, 1.0)])
        im153_tmp.filepath_raw = str(ext_src_153)
        im153_tmp.file_format = "PNG"
        im153_tmp.save()
        bpy.data.images.remove(im153_tmp, do_unlink=True)

        live153 = bpy.data.images.load(str(ext_src_153), check_existing=False)
        mat153 = bpy.data.materials.new("PreserveOnPackFail153")
        nt153 = ensure_material_node_tree(mat153)
        tn153 = nt153.nodes.new("ShaderNodeTexImage")
        tn153.image = live153
        nt153.links.new(tn153.outputs["Color"], get_node_by_type(nt153.nodes, "BSDF_PRINCIPLED").inputs["Base Color"])

        entry153 = user_materials.save_user_material(
            mat153,
            name="Preserve Pack 153",
            pack_textures=True,
            overwrite=True,
            render_thumbnail=True,
            context=bpy.context,
        )
        orig153_blend = entry153.blend_path.read_bytes()
        orig153_meta = entry153.meta_path.read_bytes()
        orig153_thumb = entry153.thumb_path.read_bytes()

        # Move/delete source file on disk and clear live data so packing cannot succeed
        ext_src_153.unlink()
        live153.reload()
        assert tuple(live153.size) == (0, 0)

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(52.0, 0.0, 0.0))
        obj153 = bpy.context.active_object
        obj153.data.materials.append(mat153)
        _sel([obj153], obj153)
        exc153_single = None
        try:
            res153_fail = bpy.ops.bp.save_user_material(
                mat_name="Preserve Pack 153",
                pack_textures=True,
                overwrite=True,
            )
            assert res153_fail == {"CANCELLED"}, f"#153: Overwrite with missing PNG returned {res153_fail}!"
        except RuntimeError as exc:
            exc153_single = exc
        assert exc153_single is not None and "Failed to pack texture" in str(exc153_single), (
            f"#153: Expected RuntimeError on missing PNG pack, got {exc153_single}"
        )
        assert entry153.blend_path.read_bytes() == orig153_blend, "#153: Old .blend overwritten on pack failure!"
        assert entry153.meta_path.read_bytes() == orig153_meta, "#153: Old .json overwritten!"
        assert entry153.thumb_path.read_bytes() == orig153_thumb, "#153: Old .png overwritten!"
        reloaded153 = user_materials.load_user_material(entry153.slug, context=bpy.context, mode="APPEND")
        assert reloaded153 is not None
        rel153_img = next(n.image for n in reloaded153.node_tree.nodes if n.type == "TEX_IMAGE")
        assert rel153_img.packed_file is not None and tuple(rel153_img.size) == (8, 8)

        # Also test missing UDIM tile 1002 preserves existing valid UDIM save
        udim_153_dir = tmp_dir / "udim_153_src"
        udim_153_dir.mkdir(parents=True, exist_ok=True)
        for tnum, rgba in ((1001, (0.8, 0.8, 0.1, 1.0)), (1002, (0.1, 0.8, 0.8, 1.0))):
            ti = bpy.data.images.new(f"u153_{tnum}", 8, 8, alpha=True)
            ti.pixels.foreach_set([c for _ in range(64) for c in rgba])
            ti.filepath_raw = str(udim_153_dir / f"u153.{tnum}.png")
            ti.file_format = "PNG"
            ti.save()
            bpy.data.images.remove(ti, do_unlink=True)
        live153_u = bpy.data.images.load(str(udim_153_dir / "u153.1001.png"), check_existing=False)
        live153_u.source = "TILED"
        if 1002 not in {t.number for t in live153_u.tiles}:
            live153_u.tiles.new(tile_number=1002)
        live153_u.reload()

        mat153_u = bpy.data.materials.new("PreserveUDIM153")
        nt153_u = ensure_material_node_tree(mat153_u)
        tn153_u = nt153_u.nodes.new("ShaderNodeTexImage")
        tn153_u.image = live153_u
        nt153_u.links.new(tn153_u.outputs["Color"], get_node_by_type(nt153_u.nodes, "BSDF_PRINCIPLED").inputs["Base Color"])
        entry153_u = user_materials.save_user_material(
            mat153_u,
            name="Preserve UDIM 153",
            pack_textures=True,
            overwrite=True,
            render_thumbnail=True,
            context=bpy.context,
        )
        orig_u_blend = entry153_u.blend_path.read_bytes()
        orig_u_meta = entry153_u.meta_path.read_bytes()
        orig_u_thumb = entry153_u.thumb_path.read_bytes()
        (udim_153_dir / "u153.1002.png").unlink()
        obj153.data.materials[0] = mat153_u
        exc153_u = None
        try:
            res153_u_fail = bpy.ops.bp.save_user_material(
                mat_name="Preserve UDIM 153",
                pack_textures=True,
                overwrite=True,
            )
            assert res153_u_fail == {"CANCELLED"}, f"#153: Missing UDIM tile save returned {res153_u_fail}!"
        except RuntimeError as exc:
            exc153_u = exc
        assert exc153_u is not None and "missing tile(s) 1002" in str(exc153_u), (
            f"#153: Expected RuntimeError mentioning missing tile 1002, got {exc153_u}"
        )
        assert entry153_u.blend_path.read_bytes() == orig_u_blend, "#153: UDIM .blend overwritten when tile 1002 missing!"
        assert entry153_u.meta_path.read_bytes() == orig_u_meta, "#153: UDIM .json overwritten when tile 1002 missing!"
        assert entry153_u.thumb_path.read_bytes() == orig_u_thumb, "#153: UDIM .png overwritten when tile 1002 missing!"

        # 9b. #151 (P2): Prefs default_bake_preset=UNREAL inherits all preset flags in new scene without overwriting edited scenes
        if real_prefs is not None:
            old_preset = real_prefs.default_bake_preset
            old_msize = real_prefs.default_map_size
            sc_edit_151 = bpy.data.scenes.new("EditedScene151")
            sc_new_151 = None
            try:
                sc_edit_151.bp_props.bake_make_ao = True
                sc_edit_151.bp_props.bake_make_normal = True
                sc_edit_151.bp_props.map_size = "512"

                real_prefs.default_bake_preset = "UNREAL"
                real_prefs.default_map_size = "4096"

                # Edited existing scene stays untouched
                assert sc_edit_151.bp_props.bake_engine_preset == "CUSTOM"
                assert sc_edit_151.bp_props.bake_make_ao is True
                assert sc_edit_151.bp_props.bake_make_normal is True
                assert sc_edit_151.bp_props.bake_normal_directx is False
                assert sc_edit_151.bp_props.bake_combine_channels is False
                assert sc_edit_151.bp_props.map_size == "512"

                # Newly created scene inherits full UNREAL preset & 4096 resolution + margin=32
                sc_new_151 = bpy.data.scenes.new("UnrealDefaultScene151")
                np_bp = sc_new_151.bp_props
                assert np_bp.bake_engine_preset == "UNREAL"
                assert np_bp.bake_make_normal is False and np_bp.bake_normal_directx is True
                assert np_bp.bake_combine_channels is True
                assert np_bp.bake_red_channel == "ao" and np_bp.bake_green_channel == "roughness" and np_bp.bake_blue_channel == "metallic"
                assert np_bp.bake_make_metallic is False and np_bp.bake_make_roughness is False and np_bp.bake_make_ao is False
                assert np_bp.bake_half_res_grayscale is False
                assert np_bp.map_size == "4096" and np_bp.bake_margin == 32
            finally:
                real_prefs.default_bake_preset = old_preset
                real_prefs.default_map_size = old_msize
                if sc_edit_151.name in bpy.data.scenes:
                    bpy.data.scenes.remove(sc_edit_151)
                if sc_new_151 is not None and sc_new_151.name in bpy.data.scenes:
                    bpy.data.scenes.remove(sc_new_151)

        # 9c. #152 (P2): BP_Decals collection is isolated per scene
        sc_a_152 = bpy.data.scenes.new("DecalSceneA152")
        sc_b_152 = bpy.data.scenes.new("DecalSceneB152")
        try:
            with bpy.context.temp_override(scene=sc_a_152):
                decal_engine.create_projector_empty(bpy.context, "Decal_SceneA_Only")
            with bpy.context.temp_override(scene=sc_b_152):
                user_materials.load_user_material(entry_dec.slug, context=bpy.context, mode="APPEND")
                col_b = decal_engine.get_decal_collection(sc_b_152)
            col_a = decal_engine.get_decal_collection(sc_a_152)
            assert col_a is not None and col_b is not None and col_a != col_b
            a_names = {o.name for o in col_a.objects}
            b_names = {o.name for o in col_b.objects}
            assert "Decal_SceneA_Only" in a_names and "Decal_SceneA_Only" not in b_names
            assert not (a_names & b_names), f"#152: Decals leaked between Scene A and Scene B: {a_names & b_names}"
        finally:
            if sc_a_152.name in bpy.data.scenes:
                bpy.data.scenes.remove(sc_a_152)
            if sc_b_152.name in bpy.data.scenes:
                bpy.data.scenes.remove(sc_b_152)

        # 9d. Cache invalidation handlers exist on load/undo/redo and clear pointer-keyed caches
        from blend_painter_3d.core import bake_presets, shader_stats

        for h_name in ("load_pre", "load_post", "undo_post", "redo_post"):
            h_list = getattr(bpy.app.handlers, h_name)
            assert bake_presets._on_history_or_load_invalidate in h_list, (
                f"bake_presets cache invalidator missing from {h_name}"
            )
            assert shader_stats._on_history_or_load_clear_stats in h_list, (
                f"shader_stats cache invalidator missing from {h_name}"
            )
        bake_presets.analyze_material_export_features(mat153_u, bpy.context)
        shader_stats.analyze_material(mat153_u)
        assert len(bake_presets._FEATURE_CACHE) > 0 and len(shader_stats._STATS_CACHE) > 0
        bake_presets._on_history_or_load_invalidate()
        shader_stats._on_history_or_load_clear_stats()
        assert len(bake_presets._FEATURE_CACHE) == 0 and len(shader_stats._STATS_CACHE) == 0

        # 9e. Codex P2: Preparation PermissionError in save_user_material leaks zero mat.copy() datablocks
        orig_mkdtemp = user_materials.tempfile.mkdtemp
        mat_cnt_before = len(bpy.data.materials)

        def _deny_save_stage(*args, **kwargs):
            prefix = kwargs.get("prefix") or ""
            if str(prefix).startswith(".bp_save_"):
                raise PermissionError("Simulated save_user_material mkdtemp PermissionError")
            return orig_mkdtemp(*args, **kwargs)

        user_materials.tempfile.mkdtemp = _deny_save_stage
        try:
            for attempt in range(3):
                got_perm = False
                try:
                    user_materials.save_user_material(
                        mat153,
                        name=f"PermFail_{attempt}",
                        pack_textures=False,
                        render_thumbnail=False,
                        context=bpy.context,
                    )
                except PermissionError:
                    got_perm = True
                assert got_perm, f"Expected PermissionError on save prep attempt {attempt}"
        finally:
            user_materials.tempfile.mkdtemp = orig_mkdtemp

        assert len(bpy.data.materials) == mat_cnt_before, (
            f"Codex P2: save prep failures leaked {len(bpy.data.materials) - mat_cnt_before} material copy/copies!"
        )
        ok_after_perm = user_materials.save_user_material(
            mat153,
            name="RecoveredAfterPermFail",
            pack_textures=False,
            render_thumbnail=False,
            context=bpy.context,
        )
        assert ok_after_perm.blend_path.exists()

        # 9f. Codex P2: Legacy scenes already sharing a single BP_Decals preserve old projectors & isolate new ones
        sc_leg_a = bpy.data.scenes.new("LegacySharedA")
        sc_leg_b = bpy.data.scenes.new("LegacySharedB")
        try:
            shared_bp_col = bpy.data.collections.new("BP_Decals")
            sc_leg_a.collection.children.link(shared_bp_col)
            sc_leg_b.collection.children.link(shared_bp_col)
            leg_old = bpy.data.objects.new("Decal_LegacyShared", None)
            shared_bp_col.objects.link(leg_old)

            with bpy.context.temp_override(scene=sc_leg_b):
                decal_engine.create_projector_empty(bpy.context, "Decal_New_B")
            with bpy.context.temp_override(scene=sc_leg_a):
                decal_engine.create_projector_empty(bpy.context, "Decal_New_A")

            objs_a = {o.name for o in sc_leg_a.collection.all_objects}
            objs_b = {o.name for o in sc_leg_b.collection.all_objects}
            assert "Decal_LegacyShared" in objs_a and "Decal_LegacyShared" in objs_b
            assert "Decal_New_B" in objs_b and "Decal_New_B" not in objs_a, (
                f"Codex P2: new Scene B decal leaked into Scene A: {objs_a}"
            )
            assert "Decal_New_A" in objs_a and "Decal_New_A" not in objs_b, (
                f"Codex P2: new Scene A decal leaked into Scene B: {objs_b}"
            )
        finally:
            if sc_leg_a.name in bpy.data.scenes:
                bpy.data.scenes.remove(sc_leg_a)
            if sc_leg_b.name in bpy.data.scenes:
                bpy.data.scenes.remove(sc_leg_b)

        # 9g & 9h. Codex P2 (legacy bake scene isolation across memory & .blend reload) + P1 (linked //Common.png)
        if real_prefs is not None:
            saved_pref_preset = real_prefs.default_bake_preset
            saved_pref_size = real_prefs.default_map_size
            saved_pref_fmt = real_prefs.default_bake_format
            try:
                # 9g-1: Legacy scene IDProps without _bp_set_* never inherit UNREAL/4096/OPEN_EXR
                sc_leg_mem = bpy.data.scenes.new("LegacyMemPropsScene")
                sc_leg_mem.bp_props["bake_make_roughness"] = True

                real_prefs.default_bake_preset = "UNREAL"
                real_prefs.default_map_size = "4096"
                real_prefs.default_bake_format = "OPEN_EXR"

                assert sc_leg_mem.bp_props.bake_engine_preset == "CUSTOM"
                assert sc_leg_mem.bp_props.bake_make_roughness is True
                assert sc_leg_mem.bp_props.bake_normal_directx is False
                assert sc_leg_mem.bp_props.bake_combine_channels is False
                assert sc_leg_mem.bp_props.bake_image_format == "PNG"
                assert sc_leg_mem.bp_props.map_size == "2048"
                bpy.data.scenes.remove(sc_leg_mem)

                # 9g-2: Legacy saved .blend with only auxiliary bake_normal_16bit IDProp freezes at CUSTOM/2048/PNG on load
                real_prefs.default_bake_preset = "CUSTOM"
                real_prefs.default_map_size = "2048"
                real_prefs.default_bake_format = "PNG"
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.context.scene.name = "LegacyDiskScene"
                bpy.context.scene.bp_props["bake_normal_16bit"] = True
                legacy_blend_fp = tmp_dir / "legacy_aux_scene.blend"
                bpy.ops.wm.save_as_mainfile(filepath=str(legacy_blend_fp))

                real_prefs.default_bake_preset = "UNREAL"
                real_prefs.default_map_size = "4096"
                real_prefs.default_bake_format = "OPEN_EXR"
                bpy.ops.wm.open_mainfile(filepath=str(legacy_blend_fp))
                leg_sc = bpy.context.scene
                assert leg_sc.bp_props.bake_engine_preset == "CUSTOM"
                assert leg_sc.bp_props.bake_normal_16bit is True
                assert leg_sc.bp_props.bake_normal_directx is False
                assert leg_sc.bp_props.bake_combine_channels is False
                assert leg_sc.bp_props.bake_image_format == "PNG"
                assert leg_sc.bp_props.map_size == "2048"

                sc_fresh = bpy.data.scenes.new("FreshAfterLegacy")
                assert sc_fresh.bp_props.bake_engine_preset == "UNREAL"
                assert sc_fresh.bp_props.bake_normal_directx is True
                assert sc_fresh.bp_props.bake_combine_channels is True
                assert sc_fresh.bp_props.map_size == "4096"
            finally:
                real_prefs.default_bake_preset = saved_pref_preset
                real_prefs.default_map_size = saved_pref_size
                real_prefs.default_bake_format = saved_pref_fmt

        # 9h. Codex P1: Linked image relative //Common.png and //CommonU.<UDIM>.png resolve against img.library
        link_lib_dir = tmp_dir / "codex_p1_lib"
        link_work_dir = tmp_dir / "codex_p1_work"
        link_lib_dir.mkdir(parents=True, exist_ok=True)
        link_work_dir.mkdir(parents=True, exist_ok=True)

        def _write_const_png(dest: Path, val: float) -> None:
            im = bpy.data.images.new("__tmp_const_p1", 8, 8, alpha=True)
            im.pixels.foreach_set([val, val, val, 1.0] * 64)
            im.filepath_raw = str(dest)
            im.file_format = "PNG"
            im.save()
            bpy.data.images.remove(im, do_unlink=True)

        _write_const_png(link_lib_dir / "Common.png", 0.251)
        _write_const_png(link_lib_dir / "CommonU.1001.png", 0.251)
        _write_const_png(link_lib_dir / "CommonU.1002.png", 0.251)
        _write_const_png(link_work_dir / "Common.png", 0.749)
        _write_const_png(link_work_dir / "CommonU.1001.png", 0.749)
        _write_const_png(link_work_dir / "CommonU.1002.png", 0.749)

        bpy.ops.wm.read_factory_settings(use_empty=True)
        lib_blend_fp = link_lib_dir / "lib.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(lib_blend_fp))

        im_lib_s = bpy.data.images.load(str(link_lib_dir / "Common.png"), check_existing=False)
        im_lib_s.colorspace_settings.name = "Non-Color"
        im_lib_s.filepath = "//Common.png"
        im_lib_u = bpy.data.images.load(str(link_lib_dir / "CommonU.1001.png"), check_existing=False)
        im_lib_u.colorspace_settings.name = "Non-Color"
        im_lib_u.source = "TILED"
        if 1002 not in {t.number for t in im_lib_u.tiles}:
            im_lib_u.tiles.new(tile_number=1002)
        im_lib_u.filepath = "//CommonU.<UDIM>.png"

        mat_lib_src = bpy.data.materials.new("LinkedCommonMat")
        mat_lib_src.use_fake_user = True
        nt_lib = ensure_material_node_tree(mat_lib_src)
        bsdf_lib = get_node_by_type(nt_lib.nodes, "BSDF_PRINCIPLED")
        tn_lib_s = nt_lib.nodes.new("ShaderNodeTexImage")
        tn_lib_s.name = "LinkedSingleTex"
        tn_lib_s.image = im_lib_s
        nt_lib.links.new(tn_lib_s.outputs["Color"], bsdf_lib.inputs["Base Color"])
        tn_lib_u = nt_lib.nodes.new("ShaderNodeTexImage")
        tn_lib_u.name = "LinkedUdimTex"
        tn_lib_u.image = im_lib_u
        nt_lib.links.new(tn_lib_u.outputs["Color"], bsdf_lib.inputs["Roughness"])
        bpy.ops.wm.save_as_mainfile(filepath=str(lib_blend_fp))

        # Switch to working .blend in link_work_dir containing conflicting 0.749 Common.png
        bpy.ops.wm.read_factory_settings(use_empty=True)
        work_blend_fp = link_work_dir / "work.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(work_blend_fp))

        mat_seed = bpy.data.materials.new("SeedTargetP1")
        ensure_material_node_tree(mat_seed)
        seed_entry_lnk = user_materials.save_user_material(
            mat_seed,
            name="Linked Pack Target",
            pack_textures=False,
            overwrite=True,
            render_thumbnail=False,
            context=bpy.context,
        )

        with bpy.data.libraries.load(str(lib_blend_fp), link=True) as (_df, dt):
            dt.materials = ["LinkedCommonMat"]
        linked_mat = bpy.data.materials["LinkedCommonMat"]
        assert linked_mat.library is not None
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        wrk_obj = bpy.context.active_object
        wrk_obj.data.materials.append(linked_mat)
        _sel([wrk_obj], wrk_obj)

        res_lnk = bpy.ops.bp.save_user_material(
            mat_name="Linked Pack Target",
            pack_textures=True,
            overwrite=True,
        )
        assert res_lnk == {"FINISHED"}
        user_materials.scan_user_materials(bpy.context, force=True)
        entry_lnk = user_materials.get_user_material_entry(seed_entry_lnk.slug, context=bpy.context)
        assert entry_lnk is not None
        live_s_img = linked_mat.node_tree.nodes["LinkedSingleTex"].image
        live_s_buf = np.empty(8 * 8 * 4, dtype=np.float32)
        live_s_img.pixels.foreach_get(live_s_buf)
        assert abs(float(live_s_buf.reshape((-1, 4))[:, 0].mean()) - 0.251) < 0.03
        app_lnk = user_materials.load_user_material(entry_lnk.slug, context=bpy.context, mode="APPEND")
        assert app_lnk is not None
        app_s_img = app_lnk.node_tree.nodes["LinkedSingleTex"].image
        app_u_img = app_lnk.node_tree.nodes["LinkedUdimTex"].image
        assert app_s_img.packed_file is not None
        s_buf = np.empty(8 * 8 * 4, dtype=np.float32)
        app_s_img.pixels.foreach_get(s_buf)
        s_mean = float(s_buf.reshape((-1, 4))[:, 0].mean())
        assert abs(s_mean - 0.251) < 0.03, (
            f"Codex P1: linked //Common.png resolved wrong file (expected ~0.251, got {s_mean:.3f})"
        )
        assert app_u_img.source == "TILED" and len(app_u_img.packed_files) == 2
        u_chk_dir = tmp_dir / "chk_lnk_udim"
        u_chk_dir.mkdir(parents=True, exist_ok=True)
        prev_u_fp = app_u_img.filepath_raw
        try:
            with bpy.context.temp_override(edit_image=app_u_img):
                bpy.ops.image.save_as(filepath=str(u_chk_dir / "chk.<UDIM>.png"), copy=True, save_as_render=False)
        finally:
            app_u_img.filepath_raw = prev_u_fp
        for tnum in (1001, 1002):
            chk_im = bpy.data.images.load(str(u_chk_dir / f"chk.{tnum}.png"), check_existing=False)
            chk_im.colorspace_settings.name = "Non-Color"
            try:
                ub = np.empty(8 * 8 * 4, dtype=np.float32)
                chk_im.pixels.foreach_get(ub)
                u_mean = float(ub.reshape((-1, 4))[:, 0].mean())
                assert abs(u_mean - 0.251) < 0.03, (
                    f"Codex P1: linked UDIM tile {tnum} resolved wrong file (expected ~0.251, got {u_mean:.3f})"
                )
            finally:
                bpy.data.images.remove(chk_im, do_unlink=True)

        print("[PASS] Audit P1/P2/P3 fixes (#151, #152, #153, linked //img.library, prep PermissionError cleanup, legacy scenes/BP_Decals, live UDIM save, node sig) & UI polish verified!")
    finally:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        user_materials.get_addon_preferences = orig_get_prefs
        user_materials.invalidate_user_material_cache()


def run_tests() -> None:
    import blend_painter_3d

    blend_painter_3d.register()
    try:
        if "Cube" in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects["Cube"], do_unlink=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _test_user_material_library(tmp_dir)
            _test_shader_alpha_emission_detection()
            _test_game_engine_presets_and_bakes(tmp_dir)
            _test_regressions_137_to_144(tmp_dir)
            _test_baker_panel_refactor_and_cache(tmp_dir)
            _test_audit_fixes_and_ui_polish(tmp_dir)
    finally:
        blend_painter_3d.unregister()

    print("[PASS] Phase 6 all checks succeeded!")


if __name__ == "__main__":
    run_tests()
