/**
 * TruthLens — Model Insights Dashboard
 *
 * Fetches real evaluation metrics, model comparison results, dataset class
 * distribution, confusion matrix, and global influential features from the
 * Python backend and renders Chart.js visualizations.
 */
(function () {
  const { API_BASE_URL, REQUEST_TIMEOUT_MS } = window.TRUTHLENS_CONFIG;
  const charts = {};

  function fmtPct(value) {
    if (typeof value !== 'number' || Number.isNaN(value)) return '—';
    return `${(value * 100).toFixed(2)}%`;
  }

  function fmtInt(value) {
    if (typeof value !== 'number' || Number.isNaN(value)) return '—';
    return value.toLocaleString();
  }

  async function fetchJson(endpoint) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const res = await fetch(`${API_BASE_URL}/api${endpoint}`, { signal: controller.signal });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `HTTP ${res.status}`);
      }
      return await res.json();
    } finally {
      clearTimeout(timer);
    }
  }

  function destroyChart(id) {
    if (charts[id]) {
      charts[id].destroy();
      delete charts[id];
    }
  }

  function renderKpis(metricsData, datasetData) {
    const m = metricsData.metrics;
    document.getElementById('kpiBestModel').textContent = metricsData.best_model;
    document.getElementById('kpiBestModelSub').textContent =
      `Selected by highest test macro F1 (${fmtPct(m.f1_score)})`;

    document.getElementById('kpiAccuracy').textContent = fmtPct(m.accuracy);
    document.getElementById('kpiAccuracySub').textContent =
      `Evaluated on ${fmtInt(datasetData.test_records)} unseen test articles`;

    document.getElementById('kpiF1').textContent = fmtPct(m.f1_score);
    document.getElementById('kpiF1Sub').textContent =
      `Precision ${fmtPct(m.precision)} · Recall ${fmtPct(m.recall)}`;

    document.getElementById('kpiDataset').textContent = fmtInt(datasetData.cleaned_records);
    document.getElementById('kpiDatasetSub').textContent =
      `${fmtInt(datasetData.raw_records)} raw → ${fmtInt(datasetData.duplicates_removed)} duplicates removed`;

    // Also update the live Statistics banner with real backend measurements
    const statAcc = document.getElementById('statAccuracy');
    const statRecords = document.getElementById('statRecords');
    const statModels = document.getElementById('statModels');
    const statNote = document.getElementById('statsNote');
    if (statAcc) statAcc.textContent = fmtPct(m.accuracy);
    if (statRecords) statRecords.textContent = fmtInt(datasetData.cleaned_records);
    if (statModels) statModels.textContent = '3';
    if (statNote) {
      statNote.textContent =
        `Measured live from the trained ${metricsData.best_model} model on the held-out 20% WELFake test split (${fmtInt(datasetData.test_records)} articles).`;
    }
  }

  function renderDatasetDistribution(datasetData) {
    const ctx = document.getElementById('datasetChart');
    if (!ctx || typeof Chart === 'undefined') return;
    destroyChart('datasetChart');

    charts.datasetChart = new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels: [
          `REAL (${fmtInt(datasetData.real_count)} · ${datasetData.real_percentage}%)`,
          `FAKE (${fmtInt(datasetData.fake_count)} · ${datasetData.fake_percentage}%)`,
        ],
        datasets: [
          {
            data: [datasetData.real_count, datasetData.fake_count],
            backgroundColor: ['#15803D', '#DC2626'],
            borderColor: '#FFFFFF',
            borderWidth: 3,
            hoverOffset: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '62%',
        plugins: {
          legend: {
            position: 'bottom',
            labels: { padding: 16, font: { family: 'Inter, sans-serif', size: 12, weight: '600' } },
          },
        },
      },
    });

    // Populate provenance metadata safely
    const list = document.getElementById('datasetMetaList');
    if (!list) return;
    list.replaceChildren();

    const items = [
      { dt: 'Dataset', dd: datasetData.source.name },
      { dt: 'License', dd: datasetData.source.license },
      { dt: 'Train / Test Split', dd: `${fmtInt(datasetData.train_records)} train / ${fmtInt(datasetData.test_records)} test (80/20 stratified)` },
      { dt: 'Deduplication', dd: `${fmtInt(datasetData.duplicates_removed)} duplicates & ${fmtInt(datasetData.short_or_empty_removed)} empty/short rows removed` },
      { dt: 'Kaggle Page', link: datasetData.source.kaggle_url, text: 'saurabhshahane/fake-news-classification' },
      { dt: 'Archive Mirror', link: datasetData.source.download_mirror_url, text: 'Hugging Face · davanstrien/WELFake' },
    ];

    items.forEach((item) => {
      const wrap = document.createElement('div');
      const dt = document.createElement('dt');
      dt.textContent = item.dt;
      const dd = document.createElement('dd');
      if (item.link) {
        const a = document.createElement('a');
        a.href = item.link;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = item.text;
        dd.appendChild(a);
      } else {
        dd.textContent = item.dd;
      }
      wrap.append(dt, dd);
      list.appendChild(wrap);
    });
  }

  function renderModelComparison(comparisonData) {
    const models = comparisonData.models || [];
    const labels = models.map((m) => m.model_name);

    // 1. Grouped Accuracy / Precision / Recall / F1 chart
    const ctx = document.getElementById('modelComparisonChart');
    if (ctx && typeof Chart !== 'undefined') {
      destroyChart('modelComparisonChart');
      charts.modelComparisonChart = new Chart(ctx, {
        type: 'bar',
        data: {
          labels,
          datasets: [
            {
              label: 'Accuracy',
              data: models.map((m) => Number((m.accuracy * 100).toFixed(2))),
              backgroundColor: '#2563EB',
              borderRadius: 6,
            },
            {
              label: 'Precision',
              data: models.map((m) => Number((m.precision * 100).toFixed(2))),
              backgroundColor: '#06B6D4',
              borderRadius: 6,
            },
            {
              label: 'Recall',
              data: models.map((m) => Number((m.recall * 100).toFixed(2))),
              backgroundColor: '#0EA5E9',
              borderRadius: 6,
            },
            {
              label: 'F1-Score',
              data: models.map((m) => Number((m.f1_score * 100).toFixed(2))),
              backgroundColor: '#15803D',
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: {
              min: 50,
              max: 100,
              ticks: { callback: (v) => `${v}%` },
              grid: { color: '#E2E8F0' },
            },
            x: { grid: { display: false } },
          },
          plugins: {
            legend: { position: 'bottom' },
            tooltip: {
              callbacks: {
                label: (ctxItem) => `${ctxItem.dataset.label}: ${ctxItem.parsed.y}%`,
              },
            },
          },
        },
      });
    }

    // 2. Comparison Table
    const tbody = document.getElementById('comparisonTableBody');
    if (!tbody) return;
    tbody.replaceChildren();

    models.forEach((m) => {
      const tr = document.createElement('tr');
      const isBest = m.model_name === comparisonData.best_model;
      if (isBest) tr.classList.add('best-row');

      const nameTd = document.createElement('td');
      nameTd.textContent = m.model_name;
      if (isBest) {
        const badge = document.createElement('span');
        badge.className = 'best-pill';
        badge.textContent = 'Selected';
        nameTd.appendChild(badge);
      }

      const cells = [
        fmtPct(m.accuracy),
        fmtPct(m.precision),
        fmtPct(m.recall),
        fmtPct(m.f1_score),
        m.roc_auc != null ? m.roc_auc.toFixed(4) : '—',
        fmtPct(m.train_accuracy),
        m.training_time_sec != null ? `${m.training_time_sec.toFixed(2)}s` : '—',
      ];

      tr.appendChild(nameTd);
      cells.forEach((val) => {
        const td = document.createElement('td');
        td.textContent = val;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  function renderConfusionMatrix(metricsData) {
    const cm = metricsData.metrics.confusion_matrix;
    const total = cm.true_real + cm.false_fake + cm.false_real + cm.true_fake;
    const maxVal = Math.max(cm.true_real, cm.false_fake, cm.false_real, cm.true_fake, 1);

    const setCell = (id, count, label, isCorrect) => {
      const el = document.getElementById(id);
      if (!el) return;
      const pct = ((count / total) * 100).toFixed(1);
      const alpha = 0.14 + (count / maxVal) * 0.72;
      el.style.background = isCorrect
        ? `rgba(21, 128, 61, ${alpha.toFixed(2)})`
        : `rgba(220, 38, 38, ${Math.max(0.12, alpha * 0.75).toFixed(2)})`;
      el.style.color = alpha > 0.55 ? '#FFFFFF' : '#0B1220';

      el.replaceChildren();
      const strong = document.createElement('strong');
      strong.textContent = fmtInt(count);
      const span = document.createElement('span');
      span.textContent = label;
      const small = document.createElement('small');
      small.textContent = `${pct}% of test set`;
      el.append(strong, span, small);
    };

    setCell('cmTrueReal', cm.true_real, 'True REAL', true);
    setCell('cmFalseFake', cm.false_fake, 'False FAKE (FP)', false);
    setCell('cmFalseReal', cm.false_real, 'False REAL (FN)', false);
    setCell('cmTrueFake', cm.true_fake, 'True FAKE', true);
  }

  function renderTopFeatures(metricsData) {
    const tf = metricsData.top_features;
    const ctx = document.getElementById('topFeaturesChart');
    if (!ctx || !tf || typeof Chart === 'undefined') return;
    destroyChart('topFeaturesChart');

    const fakeTop = (tf.fake_indicators || []).slice(0, 10);
    const realTop = (tf.real_indicators || []).slice(0, 10);

    // Build diverging horizontal bar chart: REAL weights negative (left), FAKE weights positive (right)
    const combinedLabels = [
      ...fakeTop.map((x) => x.term),
      ...realTop.map((x) => x.term),
    ];
    const combinedValues = [
      ...fakeTop.map((x) => x.weight),
      ...realTop.map((x) => -x.weight),
    ];
    const combinedColors = [
      ...fakeTop.map(() => 'rgba(220, 38, 38, 0.85)'),
      ...realTop.map(() => 'rgba(21, 128, 61, 0.85)'),
    ];

    charts.topFeaturesChart = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: combinedLabels,
        datasets: [
          {
            label: 'Learned Weight (Red = FAKE, Green = REAL)',
            data: combinedValues,
            backgroundColor: combinedColors,
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            grid: { color: '#E2E8F0' },
            title: {
              display: true,
              text: '← Stronger REAL Indicator   |   Stronger FAKE Indicator →',
              font: { size: 11, weight: '600' },
            },
          },
          y: {
            grid: { display: false },
            ticks: { font: { size: 11, weight: '600' } },
          },
        },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (item) => {
                const v = item.parsed.x;
                const dir = v >= 0 ? 'FAKE' : 'REAL';
                return `Leans ${dir} (|weight| = ${Math.abs(v).toFixed(3)})`;
              },
            },
          },
        },
      },
    });
  }

  async function loadDashboard() {
    const contentEl = document.getElementById('insightsContent');
    const offlineEl = document.getElementById('insightsOffline');
    if (!contentEl || !offlineEl) return;

    try {
      const [datasetData, metricsData, comparisonData] = await Promise.all([
        fetchJson('/dataset-info'),
        fetchJson('/metrics'),
        fetchJson('/model-comparison'),
      ]);

      offlineEl.hidden = true;
      contentEl.hidden = false;

      renderKpis(metricsData, datasetData);
      renderDatasetDistribution(datasetData);
      renderModelComparison(comparisonData);
      renderConfusionMatrix(metricsData);
      renderTopFeatures(metricsData);
    } catch (_err) {
      contentEl.hidden = true;
      offlineEl.hidden = false;
    }
  }

  window.TruthLensDashboard = { reload: loadDashboard };
  document.addEventListener('DOMContentLoaded', loadDashboard);
})();
