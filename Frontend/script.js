// ── Tab switcher (global scope — called from onclick attributes)
function switchTab(name) {
  document.querySelectorAll('.rx-tab').forEach((t, i) => {
    const names = ['immediate', 'chemical', 'organic', 'prevention', 'sevnote'];
    t.classList.toggle('active', names[i] === name);
  });
  document.querySelectorAll('.rx-panel').forEach(p => p.classList.remove('active'));
  document.getElementById(`panel-${name}`).classList.add('active');
}

// ── State
let selectedFile = null;

// ── DOM refs
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const previewContainer = document.getElementById('preview-container');
const previewImg = document.getElementById('preview-img');
const previewFilename = document.getElementById('preview-filename');
const analyzeBtn = document.getElementById('analyze-btn');
const loading = document.getElementById('loading');
const results = document.getElementById('results');

// ── Drag & Drop
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault(); dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) handleFile(file);
  else showToast('Please upload an image file', 'error');
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    previewFilename.textContent = file.name;
    dropZone.style.display = 'none';
    previewContainer.classList.add('show');
    analyzeBtn.disabled = false;
    results.classList.remove('show');
    results.style.display = 'none';
  };
  reader.readAsDataURL(file);
}

function resetUpload() {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src = '';
  dropZone.style.display = '';
  previewContainer.classList.remove('show');
  analyzeBtn.disabled = true;
  results.classList.remove('show');
  results.style.display = 'none';
  loading.classList.remove('show');
}

function resetAll() {
  resetUpload();
  window.scrollTo({ top: document.getElementById('upload-section').offsetTop - 80, behavior: 'smooth' });
}

// ── Analyze
async function analyze() {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  loading.classList.add('show');
  results.classList.remove('show');
  results.style.display = 'none';

  // Simulate step animations
  const steps = [1, 2, 3, 4];
  let i = 0;
  const stepInterval = setInterval(() => {
    if (i > 0) {
      document.getElementById(`step-${steps[i - 1]}`).classList.remove('active');
      document.getElementById(`step-${steps[i - 1]}`).classList.add('done');
    }
    if (i < steps.length) {
      document.getElementById(`step-${steps[i]}`).classList.add('active');
      i++;
    } else {
      clearInterval(stepInterval);
    }
  }, 600);

  let predictionReceived = false;
  try {
    const formData = new FormData();
    formData.append('image', selectedFile);

    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json().catch(() => null);
    if (!resp.ok) {
      throw new Error(data?.error || `Prediction request failed (HTTP ${resp.status}). Please try again and check the server logs if it continues.`);
    }
    if (!data) {
      throw new Error('The prediction service returned an invalid response. Please try again.');
    }

    clearInterval(stepInterval);
    loading.classList.remove('show');
    steps.forEach(s => {
      document.getElementById(`step-${s}`).classList.remove('active', 'done');
    });
    document.getElementById('step-1').classList.add('active');

    if (data.error) { showToast(data.error, 'error'); analyzeBtn.disabled = false; return; }

    predictionReceived = true;
    renderResults(data);

  } catch (err) {
    clearInterval(stepInterval);
    loading.classList.remove('show');
    console.error('Leaf analysis failed:', err);
    showToast(predictionReceived
      ? 'The prediction completed, but the results could not be displayed. Please refresh the page and try again.'
      : (err instanceof TypeError
        ? 'Could not reach the prediction service. It may be restarting; please wait a moment and try again.'
        : err.message), 'error');
    analyzeBtn.disabled = false;
  }
}

function renderResults(data) {
  const isHealthy = data.is_healthy;
  const cls = isHealthy ? 'healthy' : 'diseased';
  const primaryName = data.primary_disease;
  const confidence = isHealthy
    ? data.healthy_probability
    : (data.detected_diseases[0]?.probability ?? data.top_predictions[0]?.probability ?? 0);

  // Hero card
  const hero = document.getElementById('result-hero');
  hero.className = `result-hero ${cls}`;

  document.getElementById('result-icon').className = `result-icon ${cls}`;
  document.getElementById('result-icon').textContent = isHealthy ? '✅' : '⚠️';

  document.getElementById('result-status').className = `result-status ${cls}`;
  document.getElementById('result-status').textContent = isHealthy ? 'HEALTHY LEAF' : 'DISEASE DETECTED';

  document.getElementById('result-name').textContent = formatName(primaryName);
  document.getElementById('result-desc').textContent = data.description;

  const confEl = document.getElementById('conf-val');
  confEl.className = `conf-val ${cls}`;
  confEl.textContent = `${confidence}%`;

  // Severity bar
  const sevColor = data.severity_color;
  document.getElementById('sev-val').textContent = `${data.severity_score}%`;
  document.getElementById('sev-val').style.color = sevColor;
  document.getElementById('sev-label').textContent = data.severity_label;
  document.getElementById('sev-label').style.color = sevColor;
  setTimeout(() => {
    const bar = document.getElementById('sev-bar');
    bar.style.width = `${data.severity_score}%`;
    bar.style.background = sevColor;
  }, 100);

  // Healthy bar
  document.getElementById('healthy-val').textContent = `${data.healthy_probability}%`;
  document.getElementById('healthy-val').style.color = '#22c55e';
  setTimeout(() => {
    document.getElementById('healthy-bar').style.width = `${data.healthy_probability}%`;
  }, 100);

  // Treatment summary
  document.getElementById('treatment-text').textContent = data.treatment;

  // Disease pills
  const diseaseSection = document.getElementById('disease-list-section');
  const pillsContainer = document.getElementById('disease-pills');
  if (data.detected_diseases && data.detected_diseases.length > 0) {
    diseaseSection.style.display = 'block';
    pillsContainer.innerHTML = data.detected_diseases.map(d => `
    <div class="disease-pill" style="border-color:${d.color}30;">
      <div class="pill-dot" style="background:${d.color}"></div>
      <span class="pill-name">${formatName(d.name)}</span>
      <span class="pill-prob">${d.probability}%</span>
    </div>
  `).join('');
  } else {
    diseaseSection.style.display = 'none';
  }

  // ── Prescription Card
  const rx = data.prescription || {};
  const rxCardSection = document.getElementById('rx-card-section');
  const rxHealthySection = document.getElementById('rx-healthy-section');

  if (isHealthy) {
    rxCardSection.style.display = 'none';
    rxHealthySection.style.display = 'block';
    // Populate care / prevention from healthy prescription
    const organicEl = document.getElementById('rx-healthy-organic');
    const preventEl = document.getElementById('rx-healthy-prevention');
    organicEl.innerHTML = (rx.organic_alternatives || ['Continue regular watering and care.', 'Apply balanced fertilizer monthly.']).map(t => `<li>${t}</li>`).join('');
    preventEl.innerHTML = (rx.prevention_tips || ['Monitor leaves regularly.', 'Maintain proper spacing.']).map(t => `<li>${t}</li>`).join('');
  } else {
    rxHealthySection.style.display = 'none';
    rxCardSection.style.display = 'block';

    // Severity badge
    const badge = document.getElementById('rx-severity-badge');
    badge.textContent = `Severity: ${data.severity_label}`;
    badge.style.color = data.severity_color;
    badge.style.borderColor = data.severity_color + '55';
    badge.style.background = data.severity_color + '15';

    // Immediate action
    document.getElementById('rx-immediate').textContent =
      rx.immediate_action || 'Remove infected leaves. Apply appropriate treatment immediately.';

    // Chemical treatment
    const chemList = document.getElementById('rx-chem-list');
    if (rx.chemical_treatment && rx.chemical_treatment.length > 0) {
      chemList.innerHTML = rx.chemical_treatment.map(c => `
      <div class="chem-item">
        <div>
          <div class="chem-field-label">Product</div>
          <div class="chem-product">${c.product}</div>
        </div>
        <div>
          <div class="chem-field-label">Dosage</div>
          <div class="chem-field-val">${c.dosage}</div>
        </div>
        <div>
          <div class="chem-field-label">Frequency</div>
          <div class="chem-field-val">${c.frequency}</div>
        </div>
      </div>
    `).join('');
    } else {
      chemList.innerHTML = '<p style="color:var(--text-muted);font-size:14px;">No specific chemical treatment data available.</p>';
    }

    // Organic alternatives
    const orgList = document.getElementById('rx-organic-list');
    orgList.innerHTML = (rx.organic_alternatives || ['Neem oil spray as a natural alternative.', 'Consult a local agronomist.']).map(t => `<li>${t}</li>`).join('');

    // Prevention tips
    const prevList = document.getElementById('rx-prevention-list');
    prevList.innerHTML = (rx.prevention_tips || ['Improve air circulation.', 'Avoid overhead irrigation.']).map(t => `<li>${t}</li>`).join('');

    // Severity note
    const noteBox = document.getElementById('rx-sev-note-box');
    const noteText = document.getElementById('rx-sev-note-text');
    const sevColor = data.severity_color || '#f97316';
    noteBox.style.borderColor = sevColor + '44';
    noteBox.style.background = sevColor + '0d';
    noteText.textContent = rx.severity_note || `At ${data.severity_label} severity: apply treatment promptly and monitor daily.`;

    // Reset to first tab
    switchTab('immediate');
  }

  // Top predictions chart
  const predList = document.getElementById('pred-list');
  const maxProb = data.top_predictions[0]?.probability || 1;
  predList.innerHTML = data.top_predictions.map((p, i) => `
  <div class="pred-row">
    <div class="pred-name" title="${formatName(p.name)}">${formatName(p.name)}</div>
    <div class="pred-bar-wrap">
      <div class="pred-bar" id="pbar-${i}" style="width:0%;background:${p.color || '#34d399'}"></div>
    </div>
    <div class="pred-prob">${p.probability}%</div>
  </div>
`).join('');

  setTimeout(() => {
    data.top_predictions.forEach((p, i) => {
      const bar = document.getElementById(`pbar-${i}`);
      if (bar) bar.style.width = `${(p.probability / maxProb) * 100}%`;
    });
  }, 100);

  results.style.display = 'block';
  setTimeout(() => results.classList.add('show'), 10);
  analyzeBtn.disabled = false;

  setTimeout(() => {
    results.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, 200);

  showToast(isHealthy ? '✅ Leaf is healthy!' : `⚠️ ${formatName(primaryName)} detected`, isHealthy ? 'success' : 'error');
}

function formatName(name) {
  if (!name) return '';
  return name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function showToast(msg, type = 'success') {
  const toast = document.getElementById('toast');
  toast.textContent = msg;
  toast.className = `toast ${type} show`;
  setTimeout(() => toast.classList.remove('show'), 3500);
}

function scrollToUpload() {
  document.getElementById('upload-section').scrollIntoView({ behavior: 'smooth' });
}
function scrollToFeatures() {
  document.getElementById('features-section').scrollIntoView({ behavior: 'smooth' });
}

window.addEventListener('scroll', () => {
  document.getElementById('scroll-top').classList.toggle('visible', window.scrollY > 400);
});
