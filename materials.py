"""
materials.py
PBR (Physically Based Rendering) material creation for Blender.

Creates photo-realistic materials for architectural elements: walls, floors,
ceilings, doors, windows, and exterior surfaces using Blender's Principled
BSDF shader with procedural textures.

Usage (inside Blender):
    from materials import MaterialFactory
    factory = MaterialFactory()
    factory.apply_wall_material(wall_obj)
    factory.apply_floor_material(floor_obj)
"""

try:
    import bpy
    from mathutils import Vector
except ImportError:
    print("[materials] Must run inside Blender (bpy required)")


class MaterialFactory:
    """Creates and manages PBR materials for architectural visualization."""

    def __init__(self, config=None):
        self.config = config or {}
        self.materials_cache = {}

    def _get_or_create(self, name):
        if name in self.materials_cache:
            return self.materials_cache[name]
        if name in bpy.data.materials:
            mat = bpy.data.materials[name]
        else:
            mat = bpy.data.materials.new(name=name)
            mat.use_nodes = True
        self.materials_cache[name] = mat
        return mat

    def _get_bsdf(self, mat):
        return mat.node_tree.nodes.get("Principled BSDF")

    def _add_texture_coordinate(self, mat):
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        tex_coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        return mapping

    # --- Wall material ---

    def create_wall_material(self):
        """White plaster wall with subtle texture variation."""
        mat = self._get_or_create("Wall_Plaster")
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = self._get_bsdf(mat)
        if not bsdf:
            return mat

        # base color with noise for subtle variation
        color = self.config.get("wall_color", (0.92, 0.91, 0.87))
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 150.0
        noise.inputs["Detail"].default_value = 8.0

        color_ramp = nodes.new("ShaderNodeValToRGB")
        color_ramp.color_ramp.elements[0].color = (*color, 1.0)
        brighter = tuple(min(c + 0.03, 1.0) for c in color)
        color_ramp.color_ramp.elements[1].color = (*brighter, 1.0)

        links.new(noise.outputs["Fac"], color_ramp.inputs["Fac"])
        links.new(color_ramp.outputs["Color"], bsdf.inputs["Base Color"])

        bsdf.inputs["Roughness"].default_value = 0.7
        bsdf.inputs["Metallic"].default_value = 0.0

        # bump for plaster texture
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.05
        noise2 = nodes.new("ShaderNodeTexNoise")
        noise2.inputs["Scale"].default_value = 300.0
        links.new(noise2.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        return mat

    # --- Floor material ---

    def create_floor_material(self):
        """Hardwood floor with procedural wood grain."""
        mat = self._get_or_create("Floor_Hardwood")
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = self._get_bsdf(mat)
        if not bsdf:
            return mat

        color = self.config.get("floor_color", (0.55, 0.35, 0.18))

        # wave texture for wood grain
        mapping = self._add_texture_coordinate(mat)
        wave = nodes.new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = 5.0
        wave.inputs["Distortion"].default_value = 8.0
        wave.inputs["Detail"].default_value = 3.0
        links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

        color_ramp = nodes.new("ShaderNodeValToRGB")
        color_ramp.color_ramp.elements[0].color = (*color, 1.0)
        lighter = tuple(min(c + 0.12, 1.0) for c in color)
        color_ramp.color_ramp.elements[1].color = (*lighter, 1.0)
        links.new(wave.outputs["Fac"], color_ramp.inputs["Fac"])
        links.new(color_ramp.outputs["Color"], bsdf.inputs["Base Color"])

        bsdf.inputs["Roughness"].default_value = 0.35
        bsdf.inputs["Metallic"].default_value = 0.0

        # subtle bump
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.03
        links.new(wave.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        return mat

    # --- Ceiling material ---

    def create_ceiling_material(self):
        """Smooth white ceiling."""
        mat = self._get_or_create("Ceiling_White")
        bsdf = self._get_bsdf(mat)
        if not bsdf:
            return mat

        color = self.config.get("ceiling_color", (0.96, 0.96, 0.96))
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.6
        bsdf.inputs["Metallic"].default_value = 0.0
        return mat

    # --- Door material ---

    def create_door_material(self):
        """Wooden door with grain pattern."""
        mat = self._get_or_create("Door_Wood")
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = self._get_bsdf(mat)
        if not bsdf:
            return mat

        color = self.config.get("door_color", (0.42, 0.26, 0.12))

        mapping = self._add_texture_coordinate(mat)
        wave = nodes.new("ShaderNodeTexWave")
        wave.wave_type = 'BANDS'
        wave.inputs["Scale"].default_value = 3.0
        wave.inputs["Distortion"].default_value = 4.0
        links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

        color_ramp = nodes.new("ShaderNodeValToRGB")
        color_ramp.color_ramp.elements[0].color = (*color, 1.0)
        lighter = tuple(min(c + 0.08, 1.0) for c in color)
        color_ramp.color_ramp.elements[1].color = (*lighter, 1.0)
        links.new(wave.outputs["Fac"], color_ramp.inputs["Fac"])
        links.new(color_ramp.outputs["Color"], bsdf.inputs["Base Color"])

        bsdf.inputs["Roughness"].default_value = 0.4
        return mat

    # --- Glass material for windows ---

    def create_glass_material(self):
        """Translucent glass for windows."""
        mat = self._get_or_create("Window_Glass")
        bsdf = self._get_bsdf(mat)
        if not bsdf:
            return mat

        color = self.config.get("window_glass_color", (0.7, 0.85, 0.95))
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.05
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Transmission Weight"].default_value = 0.9
        bsdf.inputs["IOR"].default_value = 1.45
        mat.blend_method = 'BLEND' if hasattr(mat, 'blend_method') else None
        return mat

    # --- Exterior / Concrete ---

    def create_exterior_material(self):
        """Concrete exterior with roughness."""
        mat = self._get_or_create("Exterior_Concrete")
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = self._get_bsdf(mat)
        if not bsdf:
            return mat

        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 80.0
        noise.inputs["Detail"].default_value = 12.0

        color_ramp = nodes.new("ShaderNodeValToRGB")
        color_ramp.color_ramp.elements[0].color = (0.6, 0.58, 0.55, 1.0)
        color_ramp.color_ramp.elements[1].color = (0.7, 0.68, 0.65, 1.0)
        links.new(noise.outputs["Fac"], color_ramp.inputs["Fac"])
        links.new(color_ramp.outputs["Color"], bsdf.inputs["Base Color"])

        bsdf.inputs["Roughness"].default_value = 0.85
        bsdf.inputs["Metallic"].default_value = 0.0

        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        return mat

    # --- Apply helpers ---

    def apply_material(self, obj, mat):
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)

    def apply_wall_material(self, obj):
        self.apply_material(obj, self.create_wall_material())

    def apply_floor_material(self, obj):
        self.apply_material(obj, self.create_floor_material())

    def apply_ceiling_material(self, obj):
        self.apply_material(obj, self.create_ceiling_material())

    def apply_door_material(self, obj):
        self.apply_material(obj, self.create_door_material())

    def apply_glass_material(self, obj):
        self.apply_material(obj, self.create_glass_material())

    def apply_exterior_material(self, obj):
        self.apply_material(obj, self.create_exterior_material())

    # --- Scene lighting for photo-realism ---

    def setup_photorealistic_lighting(self):
        """Add HDRI-style environment lighting and area lights for realism."""
        # environment world shader
        world = bpy.context.scene.world
        if not world:
            world = bpy.data.worlds.new("World")
            bpy.context.scene.world = world
        world.use_nodes = True
        nodes = world.node_tree.nodes
        links = world.node_tree.links

        bg = nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.65, 0.75, 0.9, 1.0)
            bg.inputs["Strength"].default_value = 1.2

        # sun light
        if "Sun_Main" not in bpy.data.objects:
            light_data = bpy.data.lights.new(name="Sun_Main", type='SUN')
            light_data.energy = 3.0
            light_data.color = (1.0, 0.95, 0.9)
            light_obj = bpy.data.objects.new("Sun_Main", light_data)
            bpy.context.collection.objects.link(light_obj)
            light_obj.rotation_euler = (0.8, 0.2, -0.5)

        # interior area light for soft fill
        if "Area_Fill" not in bpy.data.objects:
            area_data = bpy.data.lights.new(name="Area_Fill", type='AREA')
            area_data.energy = 500.0
            area_data.size = 5.0
            area_data.color = (1.0, 0.98, 0.95)
            area_obj = bpy.data.objects.new("Area_Fill", area_data)
            bpy.context.collection.objects.link(area_obj)
            area_obj.location = (0, 0, 4000)

        # render settings for quality
        bpy.context.scene.render.engine = 'CYCLES'
        bpy.context.scene.cycles.samples = 128
        bpy.context.scene.cycles.use_denoising = True

        return True
