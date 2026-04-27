"""
furniture_generator.py
Procedural furniture generation for Blender using bpy.

Creates parametric furniture meshes (beds, tables, chairs, sofas, desks,
bookshelves, toilets, sinks) and places them in detected rooms based on
room type and size.

Usage (inside Blender):
    from furniture_generator import FurnitureGenerator
    gen = FurnitureGenerator()
    gen.place_furniture_in_rooms(rooms_data)
"""

import math
import random
import sys

try:
    import bpy
    import bmesh
    from mathutils import Vector, Matrix
except ImportError:
    print("[furniture] Must run inside Blender (bpy required)")


# --- Furniture dimensions in mm ---

FURNITURE_CATALOG = {
    "bedroom": [
        {"type": "bed", "w": 1800, "d": 2000, "h": 500, "count": 1},
        {"type": "nightstand", "w": 450, "d": 400, "h": 550, "count": 1},
        {"type": "wardrobe", "w": 1200, "d": 600, "h": 2000, "count": 1},
    ],
    "living_room": [
        {"type": "sofa", "w": 2200, "d": 900, "h": 800, "count": 1},
        {"type": "coffee_table", "w": 1000, "d": 600, "h": 400, "count": 1},
        {"type": "tv_stand", "w": 1500, "d": 400, "h": 500, "count": 1},
        {"type": "chair", "w": 600, "d": 600, "h": 900, "count": 1},
    ],
    "bathroom": [
        {"type": "toilet", "w": 400, "d": 650, "h": 400, "count": 1},
        {"type": "sink", "w": 500, "d": 450, "h": 850, "count": 1},
    ],
    "kitchen": [
        {"type": "counter", "w": 2000, "d": 600, "h": 900, "count": 1},
        {"type": "table", "w": 1200, "d": 800, "h": 750, "count": 1},
        {"type": "chair", "w": 450, "d": 450, "h": 900, "count": 2},
    ],
    "hall": [
        {"type": "sofa", "w": 2200, "d": 900, "h": 800, "count": 1},
        {"type": "table", "w": 1400, "d": 800, "h": 750, "count": 1},
        {"type": "chair", "w": 500, "d": 500, "h": 900, "count": 4},
    ],
    "corridor": [],
}


class FurnitureGenerator:
    """Generates and places procedural furniture in Blender."""

    def __init__(self):
        self.created_objects = []

    def _get_or_create_collection(self, name="Furniture"):
        if name not in bpy.data.collections:
            col = bpy.data.collections.new(name)
            bpy.context.scene.collection.children.link(col)
        return bpy.data.collections[name]

    def _link_to_collection(self, obj, col_name="Furniture"):
        col = self._get_or_create_collection(col_name)
        for c in obj.users_collection:
            c.objects.unlink(obj)
        col.objects.link(obj)

    # --- Primitive furniture creators ---

    def create_box(self, name, w, d, h, location=(0, 0, 0)):
        """Create a box mesh at given location. Dimensions in mm."""
        bpy.ops.mesh.primitive_cube_add(size=1, location=location)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = (w / 2, d / 2, h / 2)
        obj.location.z = location[2] + h / 2
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        self._link_to_collection(obj)
        self.created_objects.append(obj)
        return obj

    def create_bed(self, location=(0, 0, 0), w=1800, d=2000, h=500):
        """Procedural bed: base frame + mattress + headboard."""
        x, y, z = location

        # bed frame
        frame = self.create_box(f"Bed_Frame", w, d, h * 0.4, (x, y, z))
        self._apply_material(frame, "Wood_Dark", (0.35, 0.2, 0.1, 1))

        # mattress
        matt = self.create_box(f"Bed_Mattress", w * 0.95, d * 0.9, h * 0.5, (x, y, z + h * 0.4))
        self._apply_material(matt, "Fabric_White", (0.9, 0.9, 0.88, 1))

        # headboard
        hb = self.create_box(f"Bed_Headboard", w, 80, h * 1.4, (x, y + d / 2 - 40, z))
        self._apply_material(hb, "Wood_Dark", (0.35, 0.2, 0.1, 1))

        return [frame, matt, hb]

    def create_table(self, location=(0, 0, 0), w=1200, d=800, h=750):
        """Procedural table: top slab + 4 legs."""
        x, y, z = location
        parts = []

        # tabletop
        top = self.create_box("Table_Top", w, d, 40, (x, y, z + h - 40))
        self._apply_material(top, "Wood_Light", (0.6, 0.45, 0.25, 1))
        parts.append(top)

        # legs
        leg_w = 50
        offsets = [
            (x - w / 2 + leg_w, y - d / 2 + leg_w, z),
            (x + w / 2 - leg_w, y - d / 2 + leg_w, z),
            (x - w / 2 + leg_w, y + d / 2 - leg_w, z),
            (x + w / 2 - leg_w, y + d / 2 - leg_w, z),
        ]
        for i, (lx, ly, lz) in enumerate(offsets):
            leg = self.create_box(f"Table_Leg_{i}", leg_w, leg_w, h - 40, (lx, ly, lz))
            self._apply_material(leg, "Wood_Light", (0.6, 0.45, 0.25, 1))
            parts.append(leg)

        return parts

    def create_chair(self, location=(0, 0, 0), w=450, d=450, h=900):
        """Procedural chair: seat + backrest + 4 legs."""
        x, y, z = location
        seat_h = 450
        parts = []

        # seat
        seat = self.create_box("Chair_Seat", w, d, 40, (x, y, z + seat_h - 40))
        self._apply_material(seat, "Wood_Medium", (0.5, 0.35, 0.2, 1))
        parts.append(seat)

        # backrest
        back = self.create_box("Chair_Back", w, 40, h - seat_h, (x, y - d / 2 + 20, z + seat_h))
        self._apply_material(back, "Wood_Medium", (0.5, 0.35, 0.2, 1))
        parts.append(back)

        # legs
        leg_w = 35
        for i, (ox, oy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            lx = x + ox * (w / 2 - leg_w)
            ly = y + oy * (d / 2 - leg_w)
            leg = self.create_box(f"Chair_Leg_{i}", leg_w, leg_w, seat_h - 40, (lx, ly, z))
            self._apply_material(leg, "Wood_Medium", (0.5, 0.35, 0.2, 1))
            parts.append(leg)

        return parts

    def create_sofa(self, location=(0, 0, 0), w=2200, d=900, h=800):
        """Procedural sofa: base + seat cushion + backrest + armrests."""
        x, y, z = location
        parts = []

        # base
        base = self.create_box("Sofa_Base", w, d, 200, (x, y, z))
        self._apply_material(base, "Fabric_Gray", (0.45, 0.42, 0.4, 1))
        parts.append(base)

        # seat cushion
        cushion = self.create_box("Sofa_Cushion", w - 100, d - 200, 150, (x, y + 50, z + 200))
        self._apply_material(cushion, "Fabric_Gray", (0.5, 0.47, 0.45, 1))
        parts.append(cushion)

        # backrest
        back = self.create_box("Sofa_Back", w - 100, 200, h - 350, (x, y - d / 2 + 100, z + 350))
        self._apply_material(back, "Fabric_Gray", (0.45, 0.42, 0.4, 1))
        parts.append(back)

        # armrests
        for i, side in enumerate([-1, 1]):
            arm = self.create_box(f"Sofa_Arm_{i}", 100, d, h - 200,
                                  (x + side * (w / 2 - 50), y, z + 200))
            self._apply_material(arm, "Fabric_Gray", (0.42, 0.39, 0.37, 1))
            parts.append(arm)

        return parts

    def create_nightstand(self, location=(0, 0, 0), w=450, d=400, h=550):
        """Simple nightstand box."""
        obj = self.create_box("Nightstand", w, d, h, location)
        self._apply_material(obj, "Wood_Dark", (0.35, 0.2, 0.1, 1))
        return [obj]

    def create_wardrobe(self, location=(0, 0, 0), w=1200, d=600, h=2000):
        """Procedural wardrobe: tall box with a frame line."""
        x, y, z = location
        body = self.create_box("Wardrobe_Body", w, d, h, (x, y, z))
        self._apply_material(body, "Wood_Dark", (0.3, 0.18, 0.08, 1))
        # door line detail
        line = self.create_box("Wardrobe_Line", 10, d * 0.98, h * 0.95, (x, y, z + h * 0.025))
        self._apply_material(line, "Wood_Light", (0.55, 0.4, 0.22, 1))
        return [body, line]

    def create_toilet(self, location=(0, 0, 0), w=400, d=650, h=400):
        """Simple toilet: bowl + tank."""
        x, y, z = location
        bowl = self.create_box("Toilet_Bowl", w, d * 0.65, h, (x, y + d * 0.1, z))
        self._apply_material(bowl, "Ceramic_White", (0.95, 0.95, 0.95, 1))
        tank = self.create_box("Toilet_Tank", w * 0.85, d * 0.3, h * 1.3,
                               (x, y - d * 0.35, z))
        self._apply_material(tank, "Ceramic_White", (0.93, 0.93, 0.93, 1))
        return [bowl, tank]

    def create_sink(self, location=(0, 0, 0), w=500, d=450, h=850):
        """Simple sink: pedestal + basin."""
        x, y, z = location
        pedestal = self.create_box("Sink_Pedestal", 150, 150, h * 0.7, (x, y, z))
        self._apply_material(pedestal, "Ceramic_White", (0.95, 0.95, 0.95, 1))
        basin = self.create_box("Sink_Basin", w, d, h * 0.15, (x, y, z + h * 0.7))
        self._apply_material(basin, "Ceramic_White", (0.92, 0.92, 0.92, 1))
        return [pedestal, basin]

    def create_counter(self, location=(0, 0, 0), w=2000, d=600, h=900):
        """Kitchen counter."""
        x, y, z = location
        body = self.create_box("Counter_Body", w, d, h - 40, (x, y, z))
        self._apply_material(body, "Wood_Light", (0.6, 0.45, 0.25, 1))
        top = self.create_box("Counter_Top", w + 20, d + 20, 40, (x, y, z + h - 40))
        self._apply_material(top, "Stone_Gray", (0.7, 0.7, 0.7, 1))
        return [body, top]

    def create_coffee_table(self, location=(0, 0, 0), w=1000, d=600, h=400):
        return self.create_table(location, w, d, h)

    def create_tv_stand(self, location=(0, 0, 0), w=1500, d=400, h=500):
        """TV stand: low cabinet."""
        obj = self.create_box("TV_Stand", w, d, h, location)
        self._apply_material(obj, "Wood_Dark", (0.25, 0.15, 0.08, 1))
        return [obj]

    # --- Material helper ---

    def _apply_material(self, obj, mat_name, color_rgba):
        """Create or reuse a simple PBR material and assign it."""
        if mat_name in bpy.data.materials:
            mat = bpy.data.materials[mat_name]
        else:
            mat = bpy.data.materials.new(name=mat_name)
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = color_rgba
                if "Wood" in mat_name:
                    bsdf.inputs["Roughness"].default_value = 0.5
                elif "Fabric" in mat_name:
                    bsdf.inputs["Roughness"].default_value = 0.8
                elif "Ceramic" in mat_name:
                    bsdf.inputs["Roughness"].default_value = 0.15
                    bsdf.inputs["Metallic"].default_value = 0.0
                elif "Stone" in mat_name:
                    bsdf.inputs["Roughness"].default_value = 0.6

        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)

    # --- Placement logic ---

    def _get_creator(self, furniture_type):
        creators = {
            "bed": self.create_bed,
            "table": self.create_table,
            "chair": self.create_chair,
            "sofa": self.create_sofa,
            "nightstand": self.create_nightstand,
            "wardrobe": self.create_wardrobe,
            "toilet": self.create_toilet,
            "sink": self.create_sink,
            "counter": self.create_counter,
            "coffee_table": self.create_coffee_table,
            "tv_stand": self.create_tv_stand,
        }
        return creators.get(furniture_type)

    def place_furniture_in_rooms(self, rooms, wall_thickness=200):
        """
        Place furniture in rooms based on room type.

        Args:
            rooms: List of room dicts with keys: label, centroid_mm, width_mm, height_mm, bbox_mm
            wall_thickness: Wall thickness in mm for padding
        """
        total_placed = 0

        for room in rooms:
            label = room.get("label", "bedroom")
            catalog = FURNITURE_CATALOG.get(label, [])
            if not catalog:
                continue

            cx, cy = room["centroid_mm"]
            rw = room["width_mm"]
            rh = room["height_mm"]
            bx, by = room["bbox_mm"][0], room["bbox_mm"][1]

            padding = wall_thickness + 100
            usable_w = rw - 2 * padding
            usable_h = rh - 2 * padding

            if usable_w < 400 or usable_h < 400:
                continue

            # grid-based placement: distribute furniture within the room
            placed_in_room = []
            for item in catalog:
                creator = self._get_creator(item["type"])
                if not creator:
                    continue

                fw, fd, fh = item["w"], item["d"], item["h"]
                count = item.get("count", 1)

                for c in range(count):
                    # compute placement position within room bounds
                    fx, fy = self._compute_placement(
                        bx + padding, by + padding,
                        usable_w, usable_h,
                        fw, fd,
                        placed_in_room, item["type"], c
                    )
                    if fx is None:
                        continue

                    creator(location=(fx, fy, 0), w=fw, d=fd, h=fh)
                    placed_in_room.append((fx, fy, fw, fd))
                    total_placed += 1

        print(f"[Furniture] Placed {total_placed} furniture items in {len(rooms)} rooms")
        return total_placed

    def _compute_placement(self, room_x, room_y, room_w, room_h, fw, fd, placed, ftype, idx):
        """Find a non-overlapping position for furniture inside the room."""
        # strategy: place against walls based on type
        positions = {
            "bed": lambda: (room_x + room_w / 2, room_y + room_h - fd / 2 - 50),
            "wardrobe": lambda: (room_x + fw / 2 + 50, room_y + room_h / 2),
            "nightstand": lambda: (room_x + room_w - fw / 2 - 50, room_y + room_h - fd / 2 - 50),
            "sofa": lambda: (room_x + room_w / 2, room_y + fd / 2 + 50),
            "coffee_table": lambda: (room_x + room_w / 2, room_y + room_h / 2),
            "tv_stand": lambda: (room_x + room_w / 2, room_y + room_h - fd / 2 - 50),
            "table": lambda: (room_x + room_w / 2, room_y + room_h / 2),
            "counter": lambda: (room_x + room_w / 2, room_y + room_h - fd / 2 - 50),
            "toilet": lambda: (room_x + fw / 2 + 100, room_y + room_h - fd / 2 - 50),
            "sink": lambda: (room_x + room_w - fw / 2 - 100, room_y + room_h - fd / 2 - 50),
        }

        pos_fn = positions.get(ftype)
        if pos_fn:
            fx, fy = pos_fn()
        else:
            fx = room_x + room_w / 2
            fy = room_y + room_h / 2

        # offset for multiple items of same type
        if idx > 0:
            fx += (idx * (fw + 100))

        # bounds check
        if (fx - fw / 2 < room_x or fx + fw / 2 > room_x + room_w or
                fy - fd / 2 < room_y or fy + fd / 2 > room_y + room_h):
            return None, None

        # overlap check
        for (px, py, pw, pd) in placed:
            if (abs(fx - px) < (fw + pw) / 2 + 50 and
                    abs(fy - py) < (fd + pd) / 2 + 50):
                # try alternate position
                fx = room_x + fw / 2 + 100 + idx * (fw + 100)
                if fx + fw / 2 > room_x + room_w:
                    return None, None

        return fx, fy
