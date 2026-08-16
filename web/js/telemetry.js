/**
 * PEPAR-Net: 300mm Wafer Map Telemetry & Live Metrology HUD
 */

class WaferTelemetryManager {
  constructor() {
    this.dieGridEl = document.getElementById('dieGrid');
    this.txtDieCoord = document.getElementById('txtDieCoord');
    this.txtWaferYield = document.getElementById('txtWaferYield');
    this.txtDefectDensity = document.getElementById('txtDefectDensity');
    this.activeDie = { x: 14, y: 8 };
    this.dies = [];
  }

  init() {
    this.generate300mmWaferGrid();
  }

  generate300mmWaferGrid() {
    if (!this.dieGridEl) return;
    this.dieGridEl.innerHTML = '';
    this.dies = [];

    const gridSize = 10;
    const center = (gridSize - 1) / 2;
    const radius = 4.4;

    for (let y = 0; y < gridSize; y++) {
      for (let x = 0; x < gridSize; x++) {
        const dist = Math.sqrt((x - center) ** 2 + (y - center) ** 2);
        const cell = document.createElement('div');
        cell.className = 'die-cell';

        if (dist > radius) {
          // Outside circular 300mm wafer boundary
          cell.classList.add('die-edge-cut');
        } else {
          // Assign realistic die status
          const rand = Math.random();
          if (x === 5 && y === 4) {
            cell.classList.add('die-active'); // Current scan position
          } else if (rand < 0.05) {
            cell.classList.add('die-defect');
          } else if (rand < 0.12) {
            cell.classList.add('die-review');
          } else {
            cell.classList.add('die-pass');
          }

          cell.addEventListener('click', () => {
            this.selectDie(x + 10, y + 5, cell);
          });
        }

        this.dieGridEl.appendChild(cell);
        this.dies.push({ x, y, element: cell });
      }
    }
  }

  selectDie(dieX, dieY, element) {
    document.querySelectorAll('.die-cell').forEach(c => c.classList.remove('die-active'));
    element.classList.add('die-active');

    this.activeDie = { x: dieX, y: dieY };
    if (this.txtDieCoord) {
      this.txtDieCoord.textContent = `Die (X: ${dieX}, Y: ${dieY < 10 ? '0' + dieY : dieY})`;
    }

    // Dynamic yield update
    const randomYield = (97.8 + Math.random() * 1.8).toFixed(1);
    const randomD0 = (0.025 + Math.random() * 0.02).toFixed(3);
    if (this.txtWaferYield) this.txtWaferYield.textContent = `${randomYield}% (Pass)`;
    if (this.txtDefectDensity) this.txtDefectDensity.textContent = `${randomD0} / cm²`;
  }

  updateDefectFeed(defectInfo) {
    const feedList = document.getElementById('defectFeedList');
    const badge = document.getElementById('defectCountBadge');
    if (!feedList) return;

    if (!defectInfo || defectInfo.type === 'none') {
      feedList.innerHTML = `
        <div class="defect-card" style="border-left-color: var(--color-green); background: rgba(16, 185, 129, 0.08);">
          <div class="def-top">
            <span style="color: var(--color-green); font-weight: 700; font-family: var(--font-mono);">ZERO DEFECT</span>
            <span class="def-time">Just now</span>
          </div>
          <div class="def-type">Pristine Wafer Inspection Area</div>
          <div class="def-meta"><span>CD: 10.02nm</span><span>Yield: 100%</span></div>
          <div class="def-action" style="color: var(--color-green);">Status: Inspection Passed</div>
        </div>
      `;
      if (badge) {
        badge.textContent = '0 ACTIVE';
        badge.style.borderColor = 'var(--color-green)';
        badge.style.color = 'var(--color-green)';
        badge.style.background = 'rgba(16, 185, 129, 0.15)';
      }
      return;
    }

    feedList.innerHTML = `
      <div class="defect-card defect-critical">
        <div class="def-top">
          <span class="def-tag-critical">${defectInfo.severity.replace('_', ' ')}</span>
          <span class="def-time">0.1s ago</span>
        </div>
        <div class="def-type">${defectInfo.type}</div>
        <div class="def-meta">
          <span>CD: <strong>${defectInfo.cdNm} nm</strong></span>
          <span>Conf: <strong>${(defectInfo.confidence * 100).toFixed(1)}%</strong></span>
          <span>Die: <strong>(${this.activeDie.x}, ${this.activeDie.y < 10 ? '0' + this.activeDie.y : this.activeDie.y})</strong></span>
        </div>
        <div class="def-action">Action: Flagged for Closed-Loop APC Halt</div>
      </div>
    `;

    if (badge) {
      badge.textContent = '1 ACTIVE';
      badge.style.borderColor = 'var(--color-red)';
      badge.style.color = 'var(--color-red)';
      badge.style.background = 'rgba(239, 68, 68, 0.2)';
    }
  }
}

window.WaferTelemetryManager = WaferTelemetryManager;
