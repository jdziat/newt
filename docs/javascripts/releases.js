(function () {
  const REPO = 'jdziat/newt';
  const API_URL = `https://api.github.com/repos/${REPO}/releases/latest`;
  const CACHE_KEY = 'newt_latest_release_v1';
  const CACHE_TTL_MS = 10 * 60 * 1000;

  function formatBytes(bytes) {
    if (!bytes || bytes <= 0) return '';
    const mb = bytes / (1024 * 1024);
    return mb >= 100 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
  }

  function applyRelease(release) {
    if (!release || !release.tag_name) return;
    const tag = release.tag_name;
    const assets = Array.isArray(release.assets) ? release.assets : [];

    document.querySelectorAll('[data-release-tag]').forEach((el) => {
      const tmpl = el.getAttribute('data-release-template');
      el.textContent = tmpl ? tmpl.replaceAll('{tag}', tag) : tag;
    });

    document.querySelectorAll('[data-release-asset]').forEach((link) => {
      const suffix = link.getAttribute('data-release-asset');
      if (!suffix) return;
      const expectedName = `newt-${tag}-${suffix}`;
      const match = assets.find((a) => a.name === expectedName || a.name.endsWith(`-${suffix}`));
      if (match) {
        link.setAttribute('href', match.browser_download_url);
        link.setAttribute('title', `${match.name} (${formatBytes(match.size)})`);
        const nameEl = link.querySelector('[data-asset-name]');
        if (nameEl) nameEl.textContent = match.name;
        const sizeEl = link.parentElement && link.parentElement.querySelector('[data-asset-size]');
        if (sizeEl) {
          sizeEl.textContent = formatBytes(match.size);
          sizeEl.hidden = false;
        }
      } else {
        link.setAttribute('href', `https://github.com/${REPO}/releases/tag/${tag}`);
        const nameEl = link.querySelector('[data-asset-name]');
        if (nameEl) nameEl.textContent = expectedName;
      }
    });

    document.querySelectorAll('[data-release-sha256]').forEach((el) => {
      const sha = assets.find((a) => a.name === 'SHA256SUMS.txt');
      if (sha) {
        el.setAttribute('href', sha.browser_download_url);
      }
    });
  }

  function fetchLatestRelease() {
    try {
      const cached = sessionStorage.getItem(CACHE_KEY);
      if (cached) {
        const parsed = JSON.parse(cached);
        if (parsed && parsed.ts && Date.now() - parsed.ts < CACHE_TTL_MS && parsed.data) {
          applyRelease(parsed.data);
          return;
        }
      }
    } catch (_) {
      // Ignore storage errors (private browsing, etc.)
    }

    fetch(API_URL, { headers: { Accept: 'application/vnd.github+json' } })
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!data || !data.tag_name) return;
        try {
          sessionStorage.setItem(CACHE_KEY, JSON.stringify({ ts: Date.now(), data }));
        } catch (_) {
          // Ignore storage quota errors
        }
        applyRelease(data);
      })
      .catch(() => {
        // Keep static fallback intact
      });
  }

  function init() {
    if (document.querySelector('[data-release-tag], [data-release-asset]')) {
      fetchLatestRelease();
    }
  }

  if (typeof window.document$ !== 'undefined' && window.document$.subscribe) {
    window.document$.subscribe(init);
  } else if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
