"""Refreshed UI panels, pie menus, and popovers for 3D Blend Painter."""

from .common import BP_MT_ChannelViewer
from .pie_menu import (
    BP_MT_AttributePickerMenu,
    BP_MT_AutoFrameMenu,
    BP_MT_MasksMenu,
    BP_MT_MathMenu,
    BP_MT_MetalColorsMenu,
    BP_MT_PieMenu,
)
from .shader_panels import (
    BP_PT_CategoryPopover,
    BP_PT_ShaderGeoMasks,
    BP_PT_ShaderLibrary,
    BP_PT_ShaderPreview,
    BP_PT_ShaderQuickTools,
    BP_PT_ShaderUserMaterials,
)
from .view3d_panels import (
    BP_PT_View3DBaker,
    BP_PT_View3DDecals,
    BP_PT_View3DMasks,
    BP_PT_View3DModeling,
    BP_PT_View3DPaintMasks,
    BP_PT_View3DPreview,
    BP_PT_View3DUserMaterials,
)

UI_CLASSES: tuple[type, ...] = (
    BP_MT_ChannelViewer,
    BP_MT_AttributePickerMenu,
    BP_MT_AutoFrameMenu,
    BP_MT_MathMenu,
    BP_MT_MetalColorsMenu,
    BP_MT_MasksMenu,
    BP_MT_PieMenu,
    BP_PT_CategoryPopover,
    BP_PT_ShaderPreview,
    BP_PT_ShaderLibrary,
    BP_PT_ShaderUserMaterials,
    BP_PT_ShaderQuickTools,
    BP_PT_ShaderGeoMasks,
    BP_PT_View3DPreview,
    BP_PT_View3DBaker,
    BP_PT_View3DDecals,
    BP_PT_View3DPaintMasks,
    BP_PT_View3DMasks,
    BP_PT_View3DModeling,
    BP_PT_View3DUserMaterials,
)
