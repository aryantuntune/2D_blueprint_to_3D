"""
door_window_generator.py
Generates 3D door panels and window frames in Blender.

Instead of just boolean-subtracting holes, this module creates actual
door/window geometry: door panels with frames, window frames with glass panes.

Usage (inside Blender):
    from door_window_generator import DoorWindowGenerator
    gen = DoorWindowGenerator(material_factory)
    gen.create_door(center, width, height, angle)
    gen.create_window(center, width, height, angle, sill_height)
"""

import math

try:
    import bpy
    from mathutils import Vector, Euler
except ImportError:
    print("[door_window] Must run inside Blender")


class DoorWindowGenerator:
    """Creates 3D door and window geometry in Blender."""

    def __init__(self, material_factory=None):
        self.mat_factory = material_factory
        self.created_objects = []

    def _get_or_create_collection(self, name="Openings"):
        if name not in bpy.data.collections:
            col = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(col)
        return bpy.data.collections[name]

    def _link(self, obj):
        col = self._get_or_create_collection()
        for c in obj.users_collection:
            c.objects.unlink(obj)
        col.objects.link(obj)
        self.created_objects.append(obj)

    def _make_box(self, name, w, d, h, loc):
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (w / 2, d / 2, h / 2)
        bpy.ops.object.transform_apply(scale=True)
        self._link(obj)
        return obj

    def create_door(self, center_mm, width_mm, height_mm=2100, angle_rad=0,
                    wall_thickness=200, frame_width=60, panel_thickness=45):
        """
        Create a door with frame and panel at the given position.

        Args:
            center_mm: (x, y) position in mm
            width_mm: door opening width
            height_mm: door height
            angle_rad: rotation angle
            wall_thickness: wall thickness for frame depth
            frame_width: frame border width
            panel_thickness: door panel thickness
        """
        cx, cy = center_mm
        parts = []

        # --- Door frame (4 pieces: left, right, top, threshold) ---
        # left frame post
        left = self._make_box(
            "DoorFrame_Left", frame_width, wall_thickness, height_mm,
            (cx - width_mm / 2 + frame_width / 2, cy, height_mm / 2)
        )
        parts.append(left)

        # right frame post
        right = self._make_box(
            "DoorFrame_Right", frame_width, wall_thickness, height_mm,
            (cx + width_mm / 2 - frame_width / 2, cy, height_mm / 2)
        )
        parts.append(right)

        # top header
        header = self._make_box(
            "DoorFrame_Header", width_mm, wall_thickness, frame_width,
            (cx, cy, height_mm - frame_width / 2)
        )
        parts.append(header)

        # --- Door panel ---
        panel_w = width_mm - 2 * frame_width
        panel_h = height_mm - frame_width - 10  # small gap at bottom
        panel = self._make_box(
            "DoorPanel", panel_w, panel_thickness, panel_h,
            (cx, cy, panel_h / 2 + 5)
        )
        parts.append(panel)

        # --- Door handle (small cylinder approximated as box) ---
        handle = self._make_box(
            "DoorHandle", 20, 60, 20,
            (cx + panel_w / 2 - 80, cy - panel_thickness / 2 - 25, height_mm * 0.45)
        )
        parts.append(handle)

        # apply rotation and materials
        for obj in parts:
            obj.rotation_euler[2] = angle_rad
            # pivot around center
            if angle_rad != 0:
                dx = obj.location.x - cx
                dy = obj.location.y - cy
                cos_a = math.cos(angle_rad)
                sin_a = math.sin(angle_rad)
                obj.location.x = cx + dx * cos_a - dy * sin_a
                obj.location.y = cy + dx * sin_a + dy * cos_a

        # apply materials
        if self.mat_factory:
            for obj in [left, right, header]:
                self.mat_factory.apply_door_material(obj)
            self.mat_factory.apply_door_material(panel)
            self._apply_metal_material(handle)

        return parts

    def create_window(self, center_mm, width_mm, height_mm=1200, angle_rad=0,
                      sill_height=900, wall_thickness=200,
                      frame_width=50, glass_thickness=8):
        """
        Create a window with frame and glass pane.

        Args:
            center_mm: (x, y) position in mm
            width_mm: window width
            height_mm: window height
            angle_rad: rotation angle
            sill_height: height from floor to window sill
            wall_thickness: wall thickness
            frame_width: frame border width
            glass_thickness: glass pane thickness
        """
        cx, cy = center_mm
        z_base = sill_height
        parts = []

        # --- Window frame (4 pieces) ---
        # left
        left = self._make_box(
            "WindowFrame_Left", frame_width, wall_thickness * 0.6, height_mm,
            (cx - width_mm / 2 + frame_width / 2, cy, z_base + height_mm / 2)
        )
        parts.append(left)

        # right
        right = self._make_box(
            "WindowFrame_Right", frame_width, wall_thickness * 0.6, height_mm,
            (cx + width_mm / 2 - frame_width / 2, cy, z_base + height_mm / 2)
        )
        parts.append(right)

        # top
        top = self._make_box(
            "WindowFrame_Top", width_mm, wall_thickness * 0.6, frame_width,
            (cx, cy, z_base + height_mm - frame_width / 2)
        )
        parts.append(top)

        # sill
        sill = self._make_box(
            "WindowSill", width_mm + 40, wall_thickness * 0.8, frame_width,
            (cx, cy, z_base + frame_width / 2)
        )
        parts.append(sill)

        # --- Cross bar (horizontal divider) ---
        cross = self._make_box(
            "WindowCross", width_mm - 2 * frame_width, wall_thickness * 0.4, 25,
            (cx, cy, z_base + height_mm / 2)
        )
        parts.append(cross)

        # --- Vertical divider ---
        vert_div = self._make_box(
            "WindowVertDiv", 25, wall_thickness * 0.4, height_mm - 2 * frame_width,
            (cx, cy, z_base + height_mm / 2)
        )
        parts.append(vert_div)

        # --- Glass panes (2 panes split by cross bar) ---
        pane_w = width_mm - 2 * frame_width
        pane_h = (height_mm - 2 * frame_width - 25) / 2

        glass_top = self._make_box(
            "WindowGlass_Top", pane_w, glass_thickness, pane_h,
            (cx, cy, z_base + height_mm - frame_width - pane_h / 2)
        )
        parts.append(glass_top)

        glass_bot = self._make_box(
            "WindowGlass_Bottom", pane_w, glass_thickness, pane_h,
            (cx, cy, z_base + frame_width + pane_h / 2)
        )
        parts.append(glass_bot)

        # apply rotation
        for obj in parts:
            obj.rotation_euler[2] = angle_rad
            if angle_rad != 0:
                dx = obj.location.x - cx
                dy = obj.location.y - cy
                cos_a = math.cos(angle_rad)
                sin_a = math.sin(angle_rad)
                obj.location.x = cx + dx * cos_a - dy * sin_a
                obj.location.y = cy + dx * sin_a + dy * cos_a

        # apply materials
        if self.mat_factory:
            for obj in [left, right, top, sill, cross, vert_div]:
                self._apply_white_frame_material(obj)
            self.mat_factory.apply_glass_material(glass_top)
            self.mat_factory.apply_glass_material(glass_bot)

        return parts

    def create_boolean_cutter(self, center_mm, width_mm, height_mm, angle_rad,
                              wall_thickness, sill_height=0):
        """Create an invisible box for boolean subtraction from walls."""
        cx, cy = center_mm
        z = sill_height + height_mm / 2

        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, z))
        cutter = bpy.context.active_object
        cutter.name = "OpeningCutter"
        cutter.scale = (width_mm / 2, wall_thickness * 1.5, height_mm / 2)
        cutter.rotation_euler[2] = angle_rad
        bpy.ops.object.transform_apply(scale=True)
        return cutter

    def _apply_metal_material(self, obj):
        """Brushed metal material for handles."""
        mat_name = "Metal_Brushed"
        if mat_name in bpy.data.materials:
            mat = bpy.data.materials[mat_name]
        else:
            mat = bpy.data.materials.new(name=mat_name)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.7, 0.7, 0.72, 1.0)
                bsdf.inputs["Metallic"].default_value = 0.95
                bsdf.inputs["Roughness"].default_value = 0.3
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)

    def _apply_white_frame_material(self, obj):
        """White PVC window frame material."""
        mat_name = "WindowFrame_White"
        if mat_name in bpy.data.materials:
            mat = bpy.data.materials[mat_name]
        else:
            mat = bpy.data.materials.new(name=mat_name)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.95, 0.95, 0.95, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.25
                bsdf.inputs["Metallic"].default_value = 0.0
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)

    def process_openings(self, openings, wall_objs, wall_thickness=200, wall_height=3000):
        """
        Process all openings: boolean-subtract from walls, then create geometry.

        Args:
            openings: list of opening dicts from preprocessor JSON
            wall_objs: list of Blender wall objects
            wall_thickness: wall thickness in mm
            wall_height: wall height in mm
        """
        for op in openings:
            op_type = op.get("type", "door")
            cx, cy = op["center_mm"]
            length = op["length_mm"]
            angle = op["angle_rad"]
            height = op.get("height_mm", 2100 if op_type == "door" else 1200)
            sill_h = 0 if op_type == "door" else 900

            # boolean subtract from walls
            cutter = self.create_boolean_cutter(
                (cx, cy), length, height, angle, wall_thickness, sill_h
            )
            for wall in wall_objs:
                try:
                    mod = wall.modifiers.new(name="BoolCut", type='BOOLEAN')
                    mod.operation = 'DIFFERENCE'
                    mod.object = cutter
                    bpy.context.view_layer.objects.active = wall
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                    break
                except Exception:
                    continue
            bpy.data.objects.remove(cutter, do_unlink=True)

            # create actual door/window geometry
            if op_type == "door":
                self.create_door(
                    (cx, cy), length, height, angle, wall_thickness
                )
            else:
                self.create_window(
                    (cx, cy), length, height, angle, sill_h, wall_thickness
                )

        print(f"[Openings] Created {len(openings)} door/window elements")
