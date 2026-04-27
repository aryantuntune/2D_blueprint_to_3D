"""
vr_viewer.py
Generates a WebXR/WebGL-based 3D viewer using Three.js for interactive
visualization of exported GLB/GLTF models. Supports VR headset walkthroughs
and standard mouse/touch orbit controls.

Usage:
    python vr_viewer.py --model output/model.glb --output viewer.html
    python vr_viewer.py --model output/model.glb --serve --port 8080
"""

import argparse
import http.server
import os
import socketserver
import threading


VR_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=no">
<title>Smart 3D Environment Viewer</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ overflow: hidden; background: #1a1a2e; font-family: 'Segoe UI', sans-serif; }}
  #info {{
    position: absolute; top: 16px; left: 50%; transform: translateX(-50%);
    color: #e0e0e0; background: rgba(0,0,0,0.7); padding: 10px 24px;
    border-radius: 8px; font-size: 14px; z-index: 100;
    pointer-events: none; text-align: center;
  }}
  #controls {{
    position: absolute; bottom: 20px; left: 50%; transform: translateX(-50%);
    display: flex; gap: 12px; z-index: 100;
  }}
  .ctrl-btn {{
    background: rgba(40,40,80,0.85); color: #fff; border: 1px solid #555;
    padding: 10px 20px; border-radius: 6px; cursor: pointer; font-size: 13px;
    transition: background 0.2s;
  }}
  .ctrl-btn:hover {{ background: rgba(80,80,160,0.9); }}
  #vr-btn {{
    background: rgba(0,120,200,0.85); border-color: #0af;
  }}
  #vr-btn:hover {{ background: rgba(0,150,255,0.9); }}
  #loading {{
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    color: #aaa; font-size: 18px; z-index: 200;
  }}
  #loading .spinner {{
    width: 40px; height: 40px; border: 4px solid #333; border-top: 4px solid #0af;
    border-radius: 50%; animation: spin 1s linear infinite; margin: 0 auto 16px;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
  canvas {{ display: block; }}
</style>
</head>
<body>

<div id="info">Smart 3D Environment Viewer &mdash; Scroll to zoom, drag to orbit, right-drag to pan</div>

<div id="loading">
  <div class="spinner"></div>
  Loading 3D Model...
</div>

<div id="controls">
  <button class="ctrl-btn" id="reset-btn">Reset View</button>
  <button class="ctrl-btn" id="wireframe-btn">Wireframe</button>
  <button class="ctrl-btn" id="floor-btn">Floor Plan View</button>
  <button class="ctrl-btn" id="walkthrough-btn">Walkthrough</button>
  <button class="ctrl-btn" id="vr-btn">Enter VR</button>
</div>

<!-- Three.js from CDN -->
<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.163.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.163.0/examples/jsm/"
  }}
}}
</script>

<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
import {{ VRButton }} from 'three/addons/webxr/VRButton.js';

// --- Scene setup ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a1a2e);
scene.fog = new THREE.FogExp2(0x1a1a2e, 0.00008);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 100000);
camera.position.set(0, 5000, 8000);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.2;
renderer.xr.enabled = true;
document.body.appendChild(renderer.domElement);

// --- Lighting ---
const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(ambientLight);

const sunLight = new THREE.DirectionalLight(0xfff5e6, 2.0);
sunLight.position.set(5000, 8000, 3000);
sunLight.castShadow = true;
sunLight.shadow.mapSize.width = 2048;
sunLight.shadow.mapSize.height = 2048;
sunLight.shadow.camera.near = 100;
sunLight.shadow.camera.far = 30000;
sunLight.shadow.camera.left = -10000;
sunLight.shadow.camera.right = 10000;
sunLight.shadow.camera.top = 10000;
sunLight.shadow.camera.bottom = -10000;
scene.add(sunLight);

const fillLight = new THREE.HemisphereLight(0x87ceeb, 0x362a1e, 0.6);
scene.add(fillLight);

// --- Grid helper ---
const grid = new THREE.GridHelper(20000, 40, 0x444466, 0x333355);
grid.position.y = -1;
scene.add(grid);

// --- Controls ---
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.85;
controls.minDistance = 100;
controls.maxDistance = 50000;

// --- Model loading ---
const MODEL_PATH = '{model_path}';
let loadedModel = null;
let modelCenter = new THREE.Vector3();
let modelSize = new THREE.Vector3();
let wireframeMode = false;

const loader = new GLTFLoader();
loader.load(MODEL_PATH, (gltf) => {{
  loadedModel = gltf.scene;
  loadedModel.traverse((child) => {{
    if (child.isMesh) {{
      child.castShadow = true;
      child.receiveShadow = true;
    }}
  }});
  scene.add(loadedModel);

  // center and frame the model
  const box = new THREE.Box3().setFromObject(loadedModel);
  box.getCenter(modelCenter);
  box.getSize(modelSize);

  controls.target.copy(modelCenter);
  const maxDim = Math.max(modelSize.x, modelSize.y, modelSize.z);
  camera.position.set(
    modelCenter.x + maxDim * 0.8,
    modelCenter.y + maxDim * 0.6,
    modelCenter.z + maxDim * 0.8
  );
  controls.update();

  document.getElementById('loading').style.display = 'none';
}},
(progress) => {{
  if (progress.total > 0) {{
    const pct = Math.round(progress.loaded / progress.total * 100);
    document.getElementById('loading').innerHTML =
      `<div class="spinner"></div>Loading... ${{pct}}%`;
  }}
}},
(error) => {{
  document.getElementById('loading').innerHTML =
    `<div style="color:#f55">Failed to load model<br><small>${{error.message}}</small></div>`;
}});

// --- VR support ---
try {{
  const vrBtn = VRButton.createButton(renderer);
  // replace our custom VR button click with the Three.js VR button
  document.getElementById('vr-btn').addEventListener('click', () => {{
    vrBtn.click();
  }});
}} catch(e) {{
  document.getElementById('vr-btn').style.opacity = '0.4';
  document.getElementById('vr-btn').title = 'WebXR not available';
}}

// --- UI controls ---
document.getElementById('reset-btn').addEventListener('click', () => {{
  if (loadedModel) {{
    controls.target.copy(modelCenter);
    const maxDim = Math.max(modelSize.x, modelSize.y, modelSize.z);
    camera.position.set(
      modelCenter.x + maxDim * 0.8,
      modelCenter.y + maxDim * 0.6,
      modelCenter.z + maxDim * 0.8
    );
    controls.update();
  }}
}});

document.getElementById('wireframe-btn').addEventListener('click', () => {{
  wireframeMode = !wireframeMode;
  if (loadedModel) {{
    loadedModel.traverse((child) => {{
      if (child.isMesh && child.material) {{
        child.material.wireframe = wireframeMode;
      }}
    }});
  }}
}});

document.getElementById('floor-btn').addEventListener('click', () => {{
  if (loadedModel) {{
    camera.position.set(modelCenter.x, modelCenter.y + modelSize.y * 3, modelCenter.z);
    camera.lookAt(modelCenter);
    controls.target.copy(modelCenter);
    controls.update();
  }}
}});

// walkthrough mode - eye-level camera inside the model
let walkthroughActive = false;
document.getElementById('walkthrough-btn').addEventListener('click', () => {{
  if (!loadedModel) return;
  walkthroughActive = !walkthroughActive;
  if (walkthroughActive) {{
    // position camera at eye level inside the model
    camera.position.set(modelCenter.x, 1700, modelCenter.z);
    camera.fov = 75;
    camera.updateProjectionMatrix();
    controls.target.set(modelCenter.x + 1000, 1700, modelCenter.z);
    controls.minDistance = 0;
    controls.maxPolarAngle = Math.PI;
    controls.update();
    document.getElementById('walkthrough-btn').textContent = 'Exit Walkthrough';
  }} else {{
    camera.fov = 60;
    camera.updateProjectionMatrix();
    controls.minDistance = 100;
    controls.maxPolarAngle = Math.PI * 0.85;
    document.getElementById('reset-btn').click();
    document.getElementById('walkthrough-btn').textContent = 'Walkthrough';
  }}
}});

// --- Keyboard controls for walkthrough ---
const keys = {{}};
document.addEventListener('keydown', (e) => {{ keys[e.key.toLowerCase()] = true; }});
document.addEventListener('keyup', (e) => {{ keys[e.key.toLowerCase()] = false; }});

function handleWalkthroughMovement() {{
  if (!walkthroughActive) return;
  const speed = 50;
  const dir = new THREE.Vector3();
  camera.getWorldDirection(dir);
  dir.y = 0;
  dir.normalize();
  const right = new THREE.Vector3().crossVectors(dir, camera.up).normalize();

  if (keys['w'] || keys['arrowup']) {{
    camera.position.addScaledVector(dir, speed);
    controls.target.addScaledVector(dir, speed);
  }}
  if (keys['s'] || keys['arrowdown']) {{
    camera.position.addScaledVector(dir, -speed);
    controls.target.addScaledVector(dir, -speed);
  }}
  if (keys['a'] || keys['arrowleft']) {{
    camera.position.addScaledVector(right, -speed);
    controls.target.addScaledVector(right, -speed);
  }}
  if (keys['d'] || keys['arrowright']) {{
    camera.position.addScaledVector(right, speed);
    controls.target.addScaledVector(right, speed);
  }}
}}

// --- Resize ---
window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

// --- Render loop ---
renderer.setAnimationLoop(() => {{
  handleWalkthroughMovement();
  controls.update();
  renderer.render(scene, camera);
}});
</script>
</body>
</html>"""


def generate_viewer(model_path, output_html="viewer.html"):
    """Generate a WebXR/WebGL viewer HTML file for the given 3D model."""
    # use relative path for the model
    rel_path = os.path.basename(model_path)
    html = VR_VIEWER_HTML.format(model_path=rel_path)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[VR Viewer] Generated {output_html}")
    return output_html


def serve_viewer(directory, port=8080):
    """Start a local HTTP server to serve the viewer and model files."""
    os.chdir(directory)
    handler = http.server.SimpleHTTPRequestHandler
    handler.extensions_map.update({
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".js": "application/javascript",
    })

    with socketserver.TCPServer(("", port), handler) as httpd:
        url = f"http://localhost:{port}/viewer.html"
        print(f"[VR Viewer] Serving at {url}")
        print(f"[VR Viewer] Press Ctrl+C to stop")

        # try to open browser
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass

        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Generate WebXR 3D model viewer")
    parser.add_argument("--model", required=True, help="Path to GLB/GLTF model")
    parser.add_argument("--output", default="viewer.html", help="Output HTML path")
    parser.add_argument("--serve", action="store_true", help="Start local server")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    args = parser.parse_args()

    output_dir = os.path.dirname(args.model) or "."
    viewer_path = os.path.join(output_dir, args.output)
    generate_viewer(args.model, viewer_path)

    if args.serve:
        serve_viewer(output_dir, args.port)


if __name__ == "__main__":
    main()
