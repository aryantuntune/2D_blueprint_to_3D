"""
gis_integration.py
Google 3D Tiles integration module for importing real-world terrain and
building context into Blender scenes.

This module fetches 3D tile data from Google's 3D Tiles API, downloads
GLB tile meshes, and imports them into the Blender scene aligned with
the generated architectural model.

Usage (inside Blender):
    blender --background --python gis_integration.py -- --lat 19.033 --lon 73.029 --api_key KEY --output terrain.glb

Usage (as library):
    from gis_integration import GISIntegrator
    gis = GISIntegrator(api_key="...", lat=19.033, lon=73.029)
    gis.fetch_tiles()
    gis.import_to_blender(offset=(0, 0, 0))
"""

import json
import math
import os
import struct
import sys
import urllib.request
import urllib.error


# --- Coordinate utilities ---

WGS84_A = 6378137.0  # semi-major axis


def lat_lon_to_mercator(lat, lon):
    """Convert WGS84 lat/lon to Web Mercator (EPSG:3857) meters."""
    x = math.radians(lon) * WGS84_A
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * WGS84_A
    return x, y


def mercator_to_lat_lon(x, y):
    """Convert Web Mercator meters back to WGS84 lat/lon."""
    lon = math.degrees(x / WGS84_A)
    lat = math.degrees(2 * math.atan(math.exp(y / WGS84_A)) - math.pi / 2)
    return lat, lon


def geodetic_to_ecef(lat, lon, alt=0):
    """Convert geodetic (lat, lon, alt) to ECEF (x, y, z)."""
    a = WGS84_A
    f = 1 / 298.257223563
    e2 = 2 * f - f * f
    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    sin_lat = math.sin(lat_r)
    cos_lat = math.cos(lat_r)
    N = a / math.sqrt(1 - e2 * sin_lat * sin_lat)
    x = (N + alt) * cos_lat * math.cos(lon_r)
    y = (N + alt) * cos_lat * math.sin(lon_r)
    z = (N * (1 - e2) + alt) * sin_lat
    return x, y, z


# --- Tile math ---

def lat_lon_to_tile(lat, lon, zoom):
    """Convert lat/lon to tile x, y at given zoom level."""
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def tile_bounds(tx, ty, zoom):
    """Get lat/lon bounds of a tile."""
    n = 2 ** zoom
    lon_min = tx / n * 360.0 - 180.0
    lon_max = (tx + 1) / n * 360.0 - 180.0
    lat_max = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * ty / n))))
    lat_min = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (ty + 1) / n))))
    return lat_min, lon_min, lat_max, lon_max


# --- Google 3D Tiles API ---

TILES_API_ROOT = "https://tile.googleapis.com/v1/3dtiles/root.json"


class GISIntegrator:
    """Handles fetching and importing Google 3D Tiles."""

    def __init__(self, api_key, lat, lon, zoom=15, tile_radius=2, cache_dir="gis_cache"):
        self.api_key = api_key
        self.lat = lat
        self.lon = lon
        self.zoom = zoom
        self.tile_radius = tile_radius
        self.cache_dir = cache_dir
        self.origin_mercator = lat_lon_to_mercator(lat, lon)
        self.origin_ecef = geodetic_to_ecef(lat, lon)
        self.tiles_data = []
        os.makedirs(cache_dir, exist_ok=True)

    def _api_url(self, endpoint=""):
        base = endpoint if endpoint else TILES_API_ROOT
        sep = "&" if "?" in base else "?"
        return f"{base}{sep}key={self.api_key}"

    def _fetch_json(self, url):
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "Smart3DEnvGenerator/1.0")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            print(f"[GIS] HTTP error fetching {url}: {e.code} {e.reason}")
            return None
        except Exception as e:
            print(f"[GIS] Error fetching {url}: {e}")
            return None

    def _download_file(self, url, local_path):
        if os.path.exists(local_path):
            return local_path
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "Smart3DEnvGenerator/1.0")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                with open(local_path, "wb") as f:
                    f.write(resp.read())
            return local_path
        except Exception as e:
            print(f"[GIS] Download failed {url}: {e}")
            return None

    def fetch_tileset(self):
        """Fetch the root tileset.json from Google 3D Tiles API."""
        url = self._api_url()
        print(f"[GIS] Fetching root tileset from Google 3D Tiles API...")
        data = self._fetch_json(url)
        if data is None:
            print("[GIS] Failed to fetch root tileset. Check API key.")
            return None
        return data

    def _traverse_tileset(self, node, depth=0, max_depth=4):
        """Recursively traverse tileset tree to find content tiles."""
        tiles = []
        if "content" in node:
            uri = node["content"].get("uri") or node["content"].get("url", "")
            if uri:
                tiles.append({
                    "uri": uri,
                    "bounding_volume": node.get("boundingVolume", {}),
                    "geometric_error": node.get("geometricError", 0),
                    "depth": depth,
                })
        if depth < max_depth and "children" in node:
            for child in node["children"]:
                tiles.extend(self._traverse_tileset(child, depth + 1, max_depth))
        return tiles

    def _is_tile_in_range(self, tile_info):
        """Check if a tile's bounding volume overlaps our area of interest."""
        bv = tile_info.get("bounding_volume", {})
        if "region" in bv:
            west, south, east, north, z_min, z_max = bv["region"]
            west_d, south_d = math.degrees(west), math.degrees(south)
            east_d, north_d = math.degrees(east), math.degrees(north)
            margin = 0.01 * self.tile_radius
            if (self.lon + margin >= west_d and self.lon - margin <= east_d and
                    self.lat + margin >= south_d and self.lat - margin <= north_d):
                return True
        if "box" in bv or "sphere" in bv:
            # for box/sphere bounding volumes, include by default at low depth
            return tile_info.get("depth", 0) <= 2
        return False

    def fetch_tiles(self):
        """Fetch 3D tiles for the area of interest."""
        root = self.fetch_tileset()
        if root is None:
            print("[GIS] Cannot proceed without tileset. Generating flat terrain fallback.")
            self._generate_fallback_terrain()
            return self.tiles_data

        root_node = root.get("root", root)
        all_tiles = self._traverse_tileset(root_node)
        print(f"[GIS] Found {len(all_tiles)} tiles in tileset tree")

        relevant = [t for t in all_tiles if self._is_tile_in_range(t)]
        print(f"[GIS] {len(relevant)} tiles in area of interest")

        for tile in relevant[:20]:  # cap downloads
            uri = tile["uri"]
            if not uri.startswith("http"):
                uri = TILES_API_ROOT.rsplit("/", 1)[0] + "/" + uri
            full_url = self._api_url(uri)
            local_name = f"tile_{hash(uri) & 0xFFFFFFFF:08x}.glb"
            local_path = os.path.join(self.cache_dir, local_name)
            result = self._download_file(full_url, local_path)
            if result:
                self.tiles_data.append({
                    "path": result,
                    "bounding_volume": tile["bounding_volume"],
                })

        print(f"[GIS] Downloaded {len(self.tiles_data)} tile files")
        return self.tiles_data

    def _generate_fallback_terrain(self):
        """Generate a flat terrain plane as GLB when API is unavailable."""
        # Create a simple flat terrain grid as a fallback
        print("[GIS] Generating fallback flat terrain...")
        try:
            import trimesh
            # 500m x 500m terrain grid
            size = 500.0
            grid = trimesh.creation.box(extents=[size, size, 0.5])
            grid.apply_translation([0, 0, -0.25])
            path = os.path.join(self.cache_dir, "terrain_fallback.glb")
            grid.export(path)
            self.tiles_data.append({"path": path, "bounding_volume": {}})
            print(f"[GIS] Fallback terrain saved to {path}")
        except ImportError:
            print("[GIS] trimesh not available for fallback terrain generation")

    def compute_local_offset(self, tile_bv):
        """Compute offset to align a tile relative to our origin."""
        if "region" in tile_bv:
            west, south, east, north = [math.degrees(x) for x in tile_bv["region"][:4]]
            tile_center_lat = (south + north) / 2
            tile_center_lon = (west + east) / 2
            tx, ty = lat_lon_to_mercator(tile_center_lat, tile_center_lon)
            ox, oy = self.origin_mercator
            return (tx - ox, ty - oy, 0)
        return (0, 0, 0)

    def import_via_blossom(self, scene_offset=(0, 0, 0)):
        """
        Import terrain via the Blossom (Blosm) Blender addon if installed.
        Falls back to direct tile import if addon is not available.
        """
        try:
            import bpy
        except ImportError:
            print("[GIS] bpy not available")
            return False

        # check if Blosm addon is installed and enabled
        blosm_available = False
        try:
            if hasattr(bpy.ops, 'blosm') or 'blosm' in bpy.context.preferences.addons:
                blosm_available = True
        except Exception:
            pass

        if blosm_available:
            print("[GIS] Blosm addon detected — importing via Blossom plugin...")
            try:
                # configure Blosm settings
                bpy.context.scene.blosm.dataType = "3dtiles"
                bpy.context.scene.blosm.lat = self.lat
                bpy.context.scene.blosm.lon = self.lon
                bpy.context.scene.blosm.apiKey = self.api_key
                bpy.ops.blosm.import_data()
                print("[GIS] Blosm import complete")

                # offset imported objects
                for obj in bpy.context.selected_objects:
                    obj.location.x += scene_offset[0]
                    obj.location.y += scene_offset[1]
                    obj.location.z += scene_offset[2]

                return True
            except Exception as e:
                print(f"[GIS] Blosm import failed: {e}. Falling back to direct API.")

        # fallback: direct tile import
        print("[GIS] Blosm not available — using direct Google 3D Tiles API")
        return self.import_to_blender(scene_offset)

    def import_to_blender(self, scene_offset=(0, 0, 0), scale=1.0):
        """Import downloaded tiles into the active Blender scene (direct method)."""
        try:
            import bpy
        except ImportError:
            print("[GIS] bpy not available - must run inside Blender")
            return False

        imported = 0
        for tile in self.tiles_data:
            path = tile["path"]
            if not os.path.exists(path):
                continue

            try:
                if path.endswith(".glb") or path.endswith(".gltf"):
                    bpy.ops.import_scene.gltf(filepath=path)
                elif path.endswith(".obj"):
                    bpy.ops.wm.obj_import(filepath=path)
                else:
                    continue

                # position the imported objects
                offset = self.compute_local_offset(tile.get("bounding_volume", {}))
                for obj in bpy.context.selected_objects:
                    obj.location.x += offset[0] * scale + scene_offset[0]
                    obj.location.y += offset[1] * scale + scene_offset[1]
                    obj.location.z += offset[2] * scale + scene_offset[2]
                    obj.scale = (scale, scale, scale)

                    # add to GIS collection
                    if "GIS_Terrain" not in bpy.data.collections:
                        col = bpy.data.collections.new("GIS_Terrain")
                        bpy.context.scene.collection.children.link(col)
                    else:
                        col = bpy.data.collections["GIS_Terrain"]

                    for c in obj.users_collection:
                        c.objects.unlink(obj)
                    col.objects.link(obj)

                imported += 1
            except Exception as e:
                print(f"[GIS] Failed to import {path}: {e}")

        print(f"[GIS] Imported {imported} tiles into Blender scene")
        return imported > 0


# --- CLI mode for standalone tile fetching ---

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fetch Google 3D Tiles for a location")
    parser.add_argument("--lat", type=float, required=True, help="Latitude")
    parser.add_argument("--lon", type=float, required=True, help="Longitude")
    parser.add_argument("--api_key", required=True, help="Google API key")
    parser.add_argument("--zoom", type=int, default=15)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--cache_dir", default="gis_cache")
    args = parser.parse_args()

    gis = GISIntegrator(
        api_key=args.api_key,
        lat=args.lat, lon=args.lon,
        zoom=args.zoom,
        tile_radius=args.radius,
        cache_dir=args.cache_dir,
    )
    tiles = gis.fetch_tiles()
    print(f"Fetched {len(tiles)} tiles to {args.cache_dir}/")


if __name__ == "__main__":
    main()
