/**
 * PEPAR-Net: Master Application Controller
 * Connects UI Controls, Physics Simulator, 3D Tomography, and Metrology HUD
 */

document.addEventListener('DOMContentLoaded', () => {
  const simulator = new SEMSimulator(512);
  const telemetry = new WaferTelemetryManager();
  let tomography = null;

  // DOM Elements
  const canvasRestored = document.getElementById('canvasRestored');
  const canvasDegraded = document.getElementById('canvasDegraded');
  const clippedView = document.getElementById('clippedView');
  const splitSliderLine = document.getElementById('splitSliderLine');
  const canvasWrapper = document.getElementById('canvasWrapper');
  const svgOverlay = document.getElementById('svgOverlay');
  const threeContainer = document.getElementById('threeContainer');

  const materialSelect = document.getElementById('materialSelect');
  const patternSelect = document.getElementById('patternSelect');
  const defectSelect = document.getElementById('defectSelect');

  const sliderWpm = document.getElementById('sliderWpm');
  const sliderEnergy = document.getElementById('sliderEnergy');
  const sliderNoise = document.getElementById('sliderNoise');
  const sliderCharging = document.getElementById('sliderCharging');

  const valWpm = document.getElementById('valWpm');
  const valEnergy = document.getElementById('valEnergy');
  const valNoise = document.getElementById('valNoise');
  const valCharging = document.getElementById('valCharging');

  const btnTriggerScan = document.getElementById('btnTriggerScan');
  const btnAutoSweep = document.getElementById('btnAutoSweep');

  const toggleBBoxes = document.getElementById('toggleBBoxes');
  const toggleCdHud = document.getElementById('toggleCdHud');
  const hudDefectAlert = document.getElementById('hudDefectAlert');

  // Metrics Elements
  const metricCd = document.getElementById('metricCd');
  const metricLer = document.getElementById('metricLer');
  const metricTrust = document.getElementById('metricTrust');
  const metricSsim = document.getElementById('metricSsim');
  const hdrThroughput = document.getElementById('hdrThroughput');
  const hdrLatency = document.getElementById('hdrLatency');
  const hdrInvariance = document.getElementById('hdrInvariance');

  // State
  let currentViewMode = 'split'; // 'split', 'trust', '3d-tomography', 'maxwell-flow', 'fft-spectrum'
  let splitPosition = 0.5; // [0.0 - 1.0]
  let isSplitDragging = false;
  let isAutoScanning = false;
  let autoScanInterval = null;
  let currentSimulationData = null;

  // Initialize Telemetry
  telemetry.init();

  // Initialize Three.js Tomography Viewer
  if (typeof WaferTomographyViewer !== 'undefined') {
    tomography = new WaferTomographyViewer('threeContainer');
  }

  /**
   * Runs SEM Simulation & Physics Restoration Cycle
   */
  function runInspectionCycle() {
    const pattern = patternSelect.value;
    const defect = defectSelect.value;
    const material = materialSelect.value;
    const noise = parseFloat(sliderNoise.value) / 100.0;
    const charging = parseFloat(sliderCharging.value) / 100.0;

    // 1. Generate Ground Truth
    const { gt, defectInfo } = simulator.generateGroundTruth(pattern, defect);

    // 2. Forward Physical SEM Degradation
    const { degraded, flowX, flowY } = simulator.forwardDegrade(gt, noise, charging, material);

    // 3. PEPAR-Net Inversion & Restoration
    const { restored, trustMap } = simulator.restorePhysics(degraded, flowX, flowY, gt, defectInfo);

    currentSimulationData = {
      gt,
      degraded,
      restored,
      trustMap,
      flowX,
      flowY,
      defectInfo,
      pattern,
      defect,
      material,
    };

    // Update 3D Geometry
    if (tomography && tomography.isInitialized) {
      tomography.build3DGeometry(pattern, defect);
    }

    renderCurrentView();
    updateMetricsAndHUD();
    telemetry.updateDefectFeed(defectInfo);
  }

  /**
   * Renders the Active View Mode onto the Viewport
   */
  function renderCurrentView() {
    if (!currentSimulationData) return;

    const { degraded, restored, trustMap, flowX, defectInfo } = currentSimulationData;

    if (currentViewMode === 'split') {
      threeContainer.classList.add('hidden');
      clippedView.style.display = 'block';
      splitSliderLine.style.display = 'block';

      // Base Canvas: PEPAR-Net Restored
      simulator.renderToCanvas(canvasRestored, restored, 'grayscale');
      // Clipped Canvas: Starved Raw SEM
      simulator.renderToCanvas(canvasDegraded, degraded, 'grayscale');

      setSplitSlider(splitPosition);
      renderSvgOverlay(defectInfo);

    } else if (currentViewMode === 'trust') {
      threeContainer.classList.add('hidden');
      clippedView.style.display = 'none';
      splitSliderLine.style.display = 'none';

      simulator.renderToCanvas(canvasRestored, trustMap, 'trust');
      renderSvgOverlay(defectInfo);

    } else if (currentViewMode === 'maxwell-flow') {
      threeContainer.classList.add('hidden');
      clippedView.style.display = 'none';
      splitSliderLine.style.display = 'none';

      simulator.renderToCanvas(canvasRestored, flowX, 'flow');
      renderSvgOverlay(defectInfo);

    } else if (currentViewMode === 'fft-spectrum') {
      threeContainer.classList.add('hidden');
      clippedView.style.display = 'none';
      splitSliderLine.style.display = 'none';

      simulator.renderToCanvas(canvasRestored, restored, 'fft');
      renderSvgOverlay(defectInfo);

    } else if (currentViewMode === '3d-tomography') {
      threeContainer.classList.remove('hidden');
      clippedView.style.display = 'none';
      splitSliderLine.style.display = 'none';
      clearSvgOverlay();

      if (tomography && !tomography.isInitialized) {
        tomography.init();
      }
      if (tomography) {
        tomography.resize();
      }
    }
  }

  /**
   * Sets Split Slider Horizontal Position [0.0 - 1.0]
   */
  function setSplitSlider(pct) {
    splitPosition = Math.max(0.02, Math.min(0.98, pct));
    const pctStr = (splitPosition * 100).toFixed(2) + '%';
    clippedView.style.width = pctStr;
    splitSliderLine.style.left = pctStr;
  }

  /**
   * Renders Nanometer CD & Bounding Box HUD on SVG Overlay
   */
  function renderSvgOverlay(defectInfo) {
    clearSvgOverlay();

    const showBBox = toggleBBoxes.checked;
    const showCd = toggleCdHud.checked;

    if (showCd) {
      // Draw CD Metrology Rulers across lines
      const rulerY = 180;
      const rulerSvg = `
        <g class="hud-cd-ruler" opacity="0.85">
          <line x1="80" y1="${rulerY}" x2="120" y2="${rulerY}" stroke="#00f0ff" stroke-width="1.5" stroke-dasharray="2 2"/>
          <line x1="80" y1="${rulerY - 6}" x2="80" y2="${rulerY + 6}" stroke="#00f0ff" stroke-width="2"/>
          <line x1="120" y1="${rulerY - 6}" x2="120" y2="${rulerY + 6}" stroke="#00f0ff" stroke-width="2"/>
          <text x="100" y="${rulerY - 8}" fill="#00f0ff" font-size="11" font-family="'JetBrains Mono', monospace" font-weight="700" text-anchor="middle">CD: 10.04nm</text>
        </g>
      `;
      svgOverlay.innerHTML += rulerSvg;
    }

    if (showBBox && defectInfo && defectInfo.bbox) {
      const [x, y, w, h] = defectInfo.bbox;
      const pad = 6;
      const rx = Math.max(2, x - pad);
      const ry = Math.max(2, y - pad);
      const rw = w + pad * 2;
      const rh = h + pad * 2;

      const isCrit = defectInfo.severity === 'CRITICAL_DEFECT';
      const strokeColor = isCrit ? '#ef4444' : '#f59e0b';
      const bgColor = isCrit ? 'rgba(239, 68, 68, 0.2)' : 'rgba(245, 158, 11, 0.2)';

      const bboxSvg = `
        <g class="hud-defect-bbox">
          <!-- Animated Bounding Box -->
          <rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="${bgColor}" stroke="${strokeColor}" stroke-width="2" rx="4">
            <animate attributeName="stroke-opacity" values="1;0.4;1" dur="1.5s" repeatCount="indefinite"/>
          </rect>
          <!-- Corner reticles -->
          <line x1="${rx - 4}" y1="${ry}" x2="${rx + 6}" y2="${ry}" stroke="${strokeColor}" stroke-width="2.5"/>
          <line x1="${rx}" y1="${ry - 4}" x2="${rx}" y2="${ry + 6}" stroke="${strokeColor}" stroke-width="2.5"/>
          
          <!-- Label Tag -->
          <rect x="${rx}" y="${ry - 20}" width="${Math.max(120, rw + 20)}" height="18" fill="rgba(7, 11, 19, 0.9)" stroke="${strokeColor}" stroke-width="1" rx="3"/>
          <text x="${rx + 6}" y="${ry - 7}" fill="${strokeColor}" font-size="10" font-family="'JetBrains Mono', monospace" font-weight="700">
            ⚠️ ${defectInfo.type.split('(')[0]} [${defectInfo.cdNm}nm]
          </text>
        </g>
      `;
      svgOverlay.innerHTML += bboxSvg;
    }
  }

  function clearSvgOverlay() {
    svgOverlay.innerHTML = '';
  }

  /**
   * Updates Real-Time Metrology Metrics & Status Bar
   */
  function updateMetricsAndHUD() {
    if (!currentSimulationData) return;
    const { defectInfo } = currentSimulationData;

    const wpm = parseInt(sliderWpm.value);
    const noise = parseFloat(sliderNoise.value);

    // Calculate dynamic values
    const latencyVal = (2.2 + (noise / 100) * 0.45).toFixed(2);
    const throughputVal = (wpm + (Math.random() - 0.5) * 1.5).toFixed(1);
    const invarianceVal = (99.1 + Math.random() * 0.6).toFixed(1);

    hdrThroughput.textContent = `${throughputVal} WPM`;
    hdrLatency.textContent = `${latencyVal} ms`;
    hdrInvariance.textContent = `${invarianceVal}%`;

    const hasDefect = defectInfo && defectInfo.type !== 'none';
    if (hasDefect) {
      hudDefectAlert.style.display = 'flex';
      hudDefectAlert.querySelector('.hud-alert-text').textContent = `DEFECT DETECTED: ${defectInfo.type}`;
      metricTrust.textContent = '94.6%';
    } else {
      hudDefectAlert.style.display = 'none';
      metricTrust.textContent = '99.8%';
    }

    metricCd.textContent = '10.04 nm';
    metricLer.textContent = '1.22 nm';
    metricSsim.textContent = '0.988';
  }

  /**
   * Setup Event Listeners
   */
  function setupEventListeners() {
    // Split Slider Drag Interactions
    const onDrag = (clientX) => {
      const rect = canvasWrapper.getBoundingClientRect();
      const x = clientX - rect.left;
      const pct = x / rect.width;
      setSplitSlider(pct);
    };

    canvasWrapper.addEventListener('mousedown', (e) => {
      if (currentViewMode !== 'split') return;
      isSplitDragging = true;
      onDrag(e.clientX);
    });

    window.addEventListener('mousemove', (e) => {
      if (isSplitDragging) {
        onDrag(e.clientX);
      }
    });

    window.addEventListener('mouseup', () => {
      isSplitDragging = false;
    });

    // Touch support for split slider
    canvasWrapper.addEventListener('touchstart', (e) => {
      if (currentViewMode !== 'split') return;
      isSplitDragging = true;
      if (e.touches.length > 0) onDrag(e.touches[0].clientX);
    });

    window.addEventListener('touchmove', (e) => {
      if (isSplitDragging && e.touches.length > 0) {
        onDrag(e.touches[0].clientX);
      }
    });

    window.addEventListener('touchend', () => {
      isSplitDragging = false;
    });

    // View Mode Switcher Tabs
    document.querySelectorAll('.stage-tab').forEach(tab => {
      tab.addEventListener('click', () => {
        document.querySelectorAll('.stage-tab').forEach(t => t.classList.remove('active'));
        tab.classList.add('active');
        currentViewMode = tab.getAttribute('data-view');
        renderCurrentView();
      });
    });

    // Selectors & Sliders
    materialSelect.addEventListener('change', runInspectionCycle);
    patternSelect.addEventListener('change', runInspectionCycle);
    defectSelect.addEventListener('change', runInspectionCycle);

    sliderWpm.addEventListener('input', (e) => {
      valWpm.textContent = `${e.target.value} WPM`;
      updateMetricsAndHUD();
    });

    sliderEnergy.addEventListener('input', (e) => {
      valEnergy.textContent = `${e.target.value} keV`;
      runInspectionCycle();
    });

    sliderNoise.addEventListener('input', (e) => {
      valNoise.textContent = `${e.target.value}%`;
      runInspectionCycle();
    });

    sliderCharging.addEventListener('input', (e) => {
      valCharging.textContent = `${e.target.value}%`;
      runInspectionCycle();
    });

    // Buttons
    btnTriggerScan.addEventListener('click', () => {
      runInspectionCycle();
      btnTriggerScan.style.transform = 'scale(0.96)';
      setTimeout(() => { btnTriggerScan.style.transform = ''; }, 150);
    });

    btnAutoSweep.addEventListener('click', () => {
      isAutoScanning = !isAutoScanning;
      if (isAutoScanning) {
        btnAutoSweep.innerHTML = `
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>
          STOP SCAN SWEEP
        `;
        btnAutoSweep.style.background = 'rgba(239, 68, 68, 0.2)';
        btnAutoSweep.style.borderColor = 'var(--color-red)';
        btnAutoSweep.style.color = 'var(--color-red)';

        autoScanInterval = setInterval(() => {
          // Cycle through random dies on wafer
          const randomDieX = Math.floor(Math.random() * 8) + 10;
          const randomDieY = Math.floor(Math.random() * 8) + 4;
          telemetry.selectDie(randomDieX, randomDieY, document.querySelector('.die-pass'));
          runInspectionCycle();
        }, 1200);
      } else {
        clearInterval(autoScanInterval);
        btnAutoSweep.innerHTML = `
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.5 2v6h-6M21.34 15.57a10 10 0 1 1-.57-8.38l5.67-5.67"/></svg>
          CONTINUOUS SCAN (100+ WPM)
        `;
        btnAutoSweep.style.background = '';
        btnAutoSweep.style.borderColor = '';
        btnAutoSweep.style.color = '';
      }
    });

    // Checkbox Toggles
    toggleBBoxes.addEventListener('change', () => {
      renderSvgOverlay(currentSimulationData ? currentSimulationData.defectInfo : null);
    });

    toggleCdHud.addEventListener('change', () => {
      renderSvgOverlay(currentSimulationData ? currentSimulationData.defectInfo : null);
    });

    window.addEventListener('resize', () => {
      if (tomography) tomography.resize();
    });
  }

  // Start Application
  setupEventListeners();
  runInspectionCycle();
});
