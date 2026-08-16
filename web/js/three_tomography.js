/**
 * PEPAR-Net: 3D Wafer Trench & GAAFET Tomography Viewer
 * Powered by Three.js (WebGL)
 */

class WaferTomographyViewer {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    this.scene = null;
    this.camera = null;
    this.renderer = null;
    this.meshGroup = null;
    this.beamLines = null;
    this.isInitialized = false;
    this.isDragging = false;
    this.prevMousePos = { x: 0, y: 0 };
    this.rotation = { x: 0.6, y: 0.8 };
  }

  init() {
    if (this.isInitialized || typeof THREE === 'undefined') return;

    const width = this.container.clientWidth || 512;
    const height = this.container.clientHeight || 512;

    // 1. Scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x050811);

    // 2. Camera
    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 1000);
    this.camera.position.set(0, 45, 65);
    this.camera.lookAt(0, 0, 0);

    // 3. Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.container.appendChild(this.renderer.domElement);

    // 4. Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
    this.scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0x00f0ff, 1.2);
    dirLight1.position.set(20, 40, 20);
    this.scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x10b981, 0.8);
    dirLight2.position.set(-20, 20, -20);
    this.scene.add(dirLight2);

    // Grid Floor
    const grid = new THREE.GridHelper(50, 25, 0x00f0ff, 0x1e293b);
    grid.position.y = -5;
    this.scene.add(grid);

    // Group for 3D Nanostructures
    this.meshGroup = new THREE.Group();
    this.scene.add(this.meshGroup);

    this.setupInteractions();
    this.build3DGeometry('gaafet', 'line_fracture');
    this.animate();
    this.isInitialized = true;
  }

  setupInteractions() {
    const el = this.renderer.domElement;

    el.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.prevMousePos = { x: e.clientX, y: e.clientY };
    });

    window.addEventListener('mouseup', () => {
      this.isDragging = false;
    });

    el.addEventListener('mousemove', (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.prevMousePos.x;
      const dy = e.clientY - this.prevMousePos.y;

      this.rotation.y += dx * 0.008;
      this.rotation.x = Math.max(0.1, Math.min(Math.PI / 2.2, this.rotation.x + dy * 0.008));

      this.prevMousePos = { x: e.clientX, y: e.clientY };
    });

    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      const zoom = e.deltaY * 0.05;
      this.camera.position.z = Math.max(25, Math.min(120, this.camera.position.z + zoom));
      this.camera.position.y = Math.max(15, Math.min(80, this.camera.position.y + zoom * 0.6));
    });
  }

  build3DGeometry(patternType = 'gaafet', defectType = 'line_fracture') {
    // Clear previous objects
    while (this.meshGroup.children.length > 0) {
      const obj = this.meshGroup.children[0];
      this.meshGroup.remove(obj);
    }

    const matSilicon = new THREE.MeshStandardMaterial({
      color: 0x00b4d8,
      roughness: 0.2,
      metalness: 0.8,
    });

    const matOxide = new THREE.MeshStandardMaterial({
      color: 0x334155,
      roughness: 0.6,
      metalness: 0.2,
      transparent: true,
      opacity: 0.85,
    });

    const matDefect = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xef4444,
      emissiveIntensity: 0.6,
      roughness: 0.1,
    });

    // Substrate Base
    const baseGeo = new THREE.BoxGeometry(40, 4, 40);
    const baseMesh = new THREE.Mesh(baseGeo, matOxide);
    baseMesh.position.y = -2;
    this.meshGroup.add(baseMesh);

    if (patternType === 'gaafet' || patternType === 'euv_lines') {
      // 3D Nanosheet Stacks (3 sheets per fin)
      const numFins = 5;
      const finSpacing = 7;
      const startX = -((numFins - 1) * finSpacing) / 2;

      for (let i = 0; i < numFins; i++) {
        const xPos = startX + i * finSpacing;

        for (let level = 0; level < 3; level++) {
          const yPos = level * 3 + 2;
          const isDefective = (i === 2 && defectType !== 'none');

          if (isDefective && defectType === 'line_fracture') {
            // Broken nanosheet segment (left and right with gap)
            const sheet1 = new THREE.Mesh(new THREE.BoxGeometry(1.8, 1.2, 14), matSilicon);
            sheet1.position.set(xPos, yPos, -10);
            const sheet2 = new THREE.Mesh(new THREE.BoxGeometry(1.8, 1.2, 14), matSilicon);
            sheet2.position.set(xPos, yPos, 10);
            
            // Defect marker in gap
            const defMarker = new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.4, 4), matDefect);
            defMarker.position.set(xPos, yPos, 0);
            
            this.meshGroup.add(sheet1, sheet2, defMarker);
          } else {
            const sheetGeo = new THREE.BoxGeometry(1.8, 1.2, 34);
            const sheet = new THREE.Mesh(sheetGeo, matSilicon);
            sheet.position.set(xPos, yPos, 0);
            this.meshGroup.add(sheet);
          }
        }
      }
    } else if (patternType === 'finfet') {
      // 3D Vertical Tall Fins
      for (let x = -15; x <= 15; x += 6) {
        const finGeo = new THREE.BoxGeometry(2, 10, 36);
        const fin = new THREE.Mesh(finGeo, matSilicon);
        fin.position.set(x, 5, 0);
        this.meshGroup.add(fin);
      }
      // Cross Gate
      const gateGeo = new THREE.BoxGeometry(38, 12, 6);
      const gateMat = new THREE.MeshStandardMaterial({ color: 0xa855f7, roughness: 0.3, metalness: 0.7 });
      const gate = new THREE.Mesh(gateGeo, gateMat);
      gate.position.set(0, 6, 0);
      this.meshGroup.add(gate);
    } else if (patternType === 'contact_vias') {
      // Deep High-Aspect Ratio Vias
      for (let x = -14; x <= 14; x += 9.3) {
        for (let z = -14; z <= 14; z += 9.3) {
          const viaGeo = new THREE.CylinderGeometry(2.5, 2.5, 12, 24);
          const via = new THREE.Mesh(viaGeo, matSilicon);
          via.position.set(x, 6, z);
          this.meshGroup.add(via);
        }
      }
    }

    // Add 3D Incident Electron Beam Ray Paths
    this.createBeamRayPaths();
  }

  createBeamRayPaths() {
    const rayMat = new THREE.LineBasicMaterial({ color: 0x00f0ff, transparent: true, opacity: 0.7 });
    for (let r = 0; r < 8; r++) {
      const angle = (r / 8) * Math.PI * 2;
      const points = [
        new THREE.Vector3(Math.cos(angle) * 15, 35, Math.sin(angle) * 15),
        new THREE.Vector3(Math.cos(angle) * 4, 8, Math.sin(angle) * 4),
        new THREE.Vector3(Math.cos(angle) * 6, 18, Math.sin(angle) * 6), // scattered electron escape vector
      ];
      const geom = new THREE.BufferGeometry().setFromPoints(points);
      const line = new THREE.Line(geom, rayMat);
      this.meshGroup.add(line);
    }
  }

  animate() {
    requestAnimationFrame(() => this.animate());

    if (this.meshGroup) {
      this.meshGroup.rotation.y = this.rotation.y;
      this.meshGroup.rotation.x = this.rotation.x;
    }

    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  resize() {
    if (!this.renderer || !this.container) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }
}

window.WaferTomographyViewer = WaferTomographyViewer;
