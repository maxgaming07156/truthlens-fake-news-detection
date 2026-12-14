/**
 * TruthLens — Main Frontend Application
 *
 * Connects the News Detector UI directly to the Python FastAPI ML backend.
 * Zero simulated delays or hardcoded rule-based classification.
 */
(function () {
  const { API_BASE_URL, API_DISPLAY_URL, MAX_TEXT_CHARS, REQUEST_TIMEOUT_MS } = window.TRUTHLENS_CONFIG;
  const $ = (selector) => document.querySelector(selector);
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  document.documentElement.classList.add('js');
  const yearEl = $('#year');
  if (yearEl) yearEl.textContent = new Date().getFullYear();

  /* ---------- Mobile navigation ---------- */
  const menuToggle = $('#menuToggle');
  const navLinks = $('#navLinks');

  function setMenu(open) {
    navLinks.classList.toggle('open', open);
    menuToggle.setAttribute('aria-expanded', String(open));
  }

  menuToggle.addEventListener('click', () => setMenu(!navLinks.classList.contains('open')));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') setMenu(false);
  });

  /* ---------- Sticky header scroll treatment & active nav spy ---------- */
  const siteHeader = $('#siteHeader');
  const navAnchors = Array.from(document.querySelectorAll('.nav-links a[href^="#"]:not(.btn)'));
  const observedSections = navAnchors
    .map((a) => document.querySelector(a.getAttribute('href')))
    .filter(Boolean);

  function updateHeaderScroll() {
    if (siteHeader) siteHeader.classList.toggle('scrolled', window.scrollY > 16);
  }
  window.addEventListener('scroll', updateHeaderScroll, { passive: true });
  updateHeaderScroll();

  if ('IntersectionObserver' in window && observedSections.length) {
    const navObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const activeHref = `#${entry.target.id}`;
          navAnchors.forEach((a) => {
            const isMatch = a.getAttribute('href') === activeHref;
            a.classList.toggle('active', isMatch);
            if (isMatch) a.setAttribute('aria-current', 'location');
            else a.removeAttribute('aria-current');
          });
        });
      },
      { rootMargin: '-30% 0px -60% 0px', threshold: 0 }
    );
    observedSections.forEach((sec) => navObserver.observe(sec));
  }

  /* ---------- Smooth scrolling ---------- */
  document.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.addEventListener('click', (e) => {
      const target = document.querySelector(link.getAttribute('href'));
      if (!target) return;
      e.preventDefault();
      setMenu(false);
      target.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth' });
    });
  });

  /* ---------- Backend health & test-set sample loading ---------- */
  const statusPill = $('#backendStatus');
  const statusText = $('#backendStatusText');
  const modelMetaTag = $('#modelMetaTag');
  const offlineBanner = $('#offlineBanner');
  const samplesContainer = $('#sampleButtons');
  let backendOnline = false;
  let loadedSamples = [];

  async function fetchWithTimeout(url, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      return await fetch(url, { ...options, signal: controller.signal });
    } finally {
      clearTimeout(timer);
    }
  }

  function setBackendState(online, modelName, detail) {
    backendOnline = online;
    statusPill.classList.toggle('online', online);
    statusPill.classList.toggle('offline', !online);
    if (online) {
      statusText.textContent = `ML Backend Connected · ${modelName}`;
      modelMetaTag.textContent = `API: ${API_DISPLAY_URL}`;
      offlineBanner.hidden = true;
    } else {
      statusText.textContent = 'ML Backend Offline';
      modelMetaTag.textContent = detail || `Cannot reach ${API_DISPLAY_URL}`;
      offlineBanner.hidden = false;
    }
  }

  async function checkBackendHealth() {
    try {
      const res = await fetchWithTimeout(`${API_BASE_URL}/api/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (data.model_loaded) {
        setBackendState(true, data.best_model);
        await loadTestSamples();
      } else {
        setBackendState(false, null, data.error || 'Model artifacts not loaded');
      }
    } catch (_err) {
      setBackendState(false, null, `Backend unavailable at ${API_DISPLAY_URL}`);
    }
  }

  async function loadTestSamples() {
    try {
      const res = await fetchWithTimeout(`${API_BASE_URL}/api/samples`);
      if (!res.ok) return;
      const data = await res.json();
      loadedSamples = Array.isArray(data.samples) ? data.samples : [];
      renderSampleButtons();
    } catch (_err) {
      // Non-fatal: users can still paste any custom text
    }
  }

  function renderSampleButtons() {
    if (!samplesContainer) return;
    samplesContainer.replaceChildren();
    if (!loadedSamples.length) return;

    const label = document.createElement('span');
    label.textContent = 'Load unseen test-set example:';
    samplesContainer.appendChild(label);

    loadedSamples.forEach((sample) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `chip ${sample.true_label === 'FAKE' ? 'chip-fake' : 'chip-real'}`;
      btn.textContent = sample.button_label;
      btn.title = `${sample.title} (${sample.origin})`;
      btn.addEventListener('click', () => {
        setText(sample.text);
        newsText.focus();
      });
      samplesContainer.appendChild(btn);
    });
  }

  /* ---------- Detector interface ---------- */
  const newsText = $('#newsText');
  const newsError = $('#newsError');
  const analyzeBtn = $('#analyzeBtn');
  const loader = $('#loader');
  const result = $('#result');
  let requestId = 0;

  function updateCount() {
    $('#charCount').textContent = `${newsText.value.length.toLocaleString()} / ${MAX_TEXT_CHARS.toLocaleString()} characters`;
  }

  function resetOutput() {
    requestId++;
    loader.hidden = true;
    result.hidden = true;
    analyzeBtn.disabled = false;
    newsError.textContent = '';
    newsText.classList.remove('invalid');
  }

  function setText(value) {
    newsText.value = value;
    updateCount();
    resetOutput();
  }

  function showResult(data) {
    const isFake = data.label === 'FAKE';
    const isUncertain = data.uncertainty_level === 'low_confidence';

    result.classList.toggle('fake', isFake && !isUncertain);
    result.classList.toggle('uncertain', isUncertain);

    $('#resultIcon').setAttribute('href', isUncertain ? '#i-alert' : isFake ? '#i-alert' : '#i-check');
    $('#resultLabel').textContent = isUncertain
      ? `UNCERTAIN (Leaning ${data.label})`
      : `${data.label} NEWS`;
    $('#resultScore').textContent = `${data.confidence}%`;
    $('#resultScoreLabel').textContent = `${data.model_name} probability`;

    $('#probRealLabel').textContent = `REAL: ${data.probabilities.REAL}%`;
    $('#probFakeLabel').textContent = `FAKE: ${data.probabilities.FAKE}%`;

    $('#uncertaintyBadge').textContent = data.uncertainty_note;
    $('#resultText').textContent = data.explanation;

    // Render influential TF-IDF features safely
    const termsWrap = $('#resultTerms');
    termsWrap.replaceChildren();
    if (Array.isArray(data.influential_terms) && data.influential_terms.length) {
      data.influential_terms.forEach((item) => {
        const pill = document.createElement('span');
        pill.className = `term-pill ${item.direction === 'FAKE' ? 'dir-fake' : 'dir-real'}`;
        pill.textContent = `"${item.term}"`;
        const tag = document.createElement('small');
        tag.textContent = `→ ${item.direction}`;
        pill.appendChild(tag);
        termsWrap.appendChild(pill);
      });
    } else {
      const empty = document.createElement('span');
      empty.className = 'model-meta-tag';
      empty.textContent = 'No individual high-weight terms dominated this prediction.';
      termsWrap.appendChild(empty);
    }

    // Text stats metadata
    const statsRow = $('#resultStatsRow');
    statsRow.replaceChildren();
    if (data.text_stats) {
      const items = [
        `Cleaned words: ${data.text_stats.cleaned_word_count}`,
        `Matched TF-IDF terms: ${data.text_stats.matched_vocab_terms}`,
        `Model: ${data.model_name}`,
      ];
      items.forEach((txt) => {
        const span = document.createElement('span');
        span.textContent = txt;
        statsRow.appendChild(span);
      });
    }

    $('#resultDisclaimer').textContent = data.disclaimer;
    $('#progress').setAttribute('aria-valuenow', String(data.confidence));

    const fill = $('#progressFill');
    fill.style.width = '0';
    result.hidden = false;
    void fill.offsetWidth;
    fill.style.width = `${data.confidence}%`;
    result.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'nearest' });
  }

  async function classifyNews(text) {
    const res = await fetchWithTimeout(`${API_BASE_URL}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });

    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail =
        typeof body.detail === 'string'
          ? body.detail
          : Array.isArray(body.detail) && body.detail[0]?.msg
            ? body.detail[0].msg
            : `Backend error (HTTP ${res.status})`;
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    return body;
  }

  analyzeBtn.addEventListener('click', async () => {
    const text = newsText.value.trim();
    resetOutput();

    if (!text) {
      newsError.textContent = 'Please paste a news headline or article first.';
      newsText.classList.add('invalid');
      newsText.focus();
      return;
    }

    const alphaCount = (text.match(/[a-zA-Z]/g) || []).length;
    if (alphaCount < 10) {
      newsError.textContent = 'Please enter at least a few English words (minimum 10 letters) for NLP classification.';
      newsText.classList.add('invalid');
      newsText.focus();
      return;
    }

    const currentRequest = requestId;
    analyzeBtn.disabled = true;
    loader.hidden = false;

    try {
      const data = await classifyNews(text);
      if (currentRequest === requestId) {
        if (!backendOnline) setBackendState(true, data.model_name);
        showResult(data);
      }
    } catch (error) {
      if (currentRequest === requestId) {
        if (error.name === 'AbortError') {
          newsError.textContent = 'Request timed out while waiting for the ML backend.';
        } else if (error.status) {
          newsError.textContent = error.message;
        } else {
          setBackendState(false, null, `Cannot reach ${API_DISPLAY_URL}`);
          newsError.textContent =
            'Cannot reach the TruthLens ML backend API. Please check the backend service and try again.';
        }
      }
    } finally {
      if (currentRequest === requestId) {
        loader.hidden = true;
        analyzeBtn.disabled = false;
      }
    }
  });

  newsText.addEventListener('input', () => {
    updateCount();
    resetOutput();
  });

  $('#clearBtn').addEventListener('click', () => {
    setText('');
    newsText.focus();
  });

  $('#againBtn').addEventListener('click', () => {
    setText('');
    $('#detector').scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth' });
    newsText.focus({ preventScroll: true });
  });

  $('#retryBackendBtn').addEventListener('click', async () => {
    await checkBackendHealth();
    if (window.TruthLensDashboard) {
      await window.TruthLensDashboard.reload();
    }
  });

  $('#retryInsightsBtn').addEventListener('click', async () => {
    await checkBackendHealth();
    if (window.TruthLensDashboard) {
      await window.TruthLensDashboard.reload();
    }
  });

  /* ---------- Scroll reveal ---------- */
  if ('IntersectionObserver' in window) {
    const revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add('visible');
          revealObserver.unobserve(entry.target);
        });
      },
      { threshold: 0.1 }
    );
    document.querySelectorAll('.reveal').forEach((el) => revealObserver.observe(el));
  } else {
    document.querySelectorAll('.reveal').forEach((el) => el.classList.add('visible'));
  }

  /* ---------- Contact form validation (honest academic demo) ---------- */
  const contactForm = $('#contactForm');
  const rules = {
    name: (v) => (v.length >= 2 ? '' : 'Please enter your name (at least 2 characters).'),
    email: (v) => (/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(v) ? '' : 'Please enter a valid email address.'),
    message: (v) => (v.length >= 10 ? '' : 'Message must be at least 10 characters.'),
  };

  function validateField(id) {
    const input = $('#' + id);
    const message = rules[id](input.value.trim());
    $(`#${id}Error`).textContent = message;
    input.classList.toggle('invalid', Boolean(message));
    input.setAttribute('aria-invalid', String(Boolean(message)));
    return !message;
  }

  contactForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const info = $('#formInfo');
    info.hidden = true;

    const invalid = Object.keys(rules).filter((id) => !validateField(id));
    if (invalid.length) {
      $('#' + invalid[0]).focus();
      return;
    }

    info.textContent =
      'Validation passed. Note: this academic project does not connect to an email server, so no message was transmitted or stored.';
    info.hidden = false;
    contactForm.reset();
  });

  contactForm.addEventListener('input', (e) => {
    $('#formInfo').hidden = true;
    if (e.target.classList.contains('invalid')) validateField(e.target.id);
  });

  // Initial startup
  updateCount();
  checkBackendHealth();
})();
