/**
 * TruthLens Frontend Configuration
 *
 * Resolves the API base URL for both Vercel production and local development.
 * All requests target `${API_BASE_URL}/api/<endpoint>`.
 *
 * Priority:
 *   1. URL query parameter (?api=https://...)
 *   2. Build-time environment variable (window.TRUTHLENS_API_URL via js/env-config.js)
 *   3. Same-origin ("") on production HTTPS / Vercel / FastAPI server (port 8000)
 *   4. Local static dev fallback (http://127.0.0.1:8000) only when opened on a
 *      separate localhost static port (e.g., 3000/5500) or file://
 */
(function () {
  const params = new URLSearchParams(window.location.search);
  const queryApi = params.get('api');
  const envApi = typeof window.TRUTHLENS_API_URL === 'string' ? window.TRUTHLENS_API_URL.trim() : '';

  const normalizeBase = (url) => url.replace(/\/+$/, '').replace(/\/api$/i, '');

  const isLocalHost =
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.protocol === 'file:';

  let baseUrl = '';
  if (queryApi && /^https?:\/\//i.test(queryApi)) {
    baseUrl = normalizeBase(queryApi);
  } else if (envApi && /^https?:\/\//i.test(envApi)) {
    baseUrl = normalizeBase(envApi);
  } else if (isLocalHost && window.location.port !== '8000') {
    baseUrl = 'http://127.0.0.1:8000';
  }

  window.TRUTHLENS_CONFIG = Object.freeze({
    API_BASE_URL: baseUrl,
    API_DISPLAY_URL: baseUrl || `${window.location.origin}/api`,
    MAX_TEXT_CHARS: 15000,
    REQUEST_TIMEOUT_MS: 25000,
  });
})();
