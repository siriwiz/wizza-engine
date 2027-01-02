'use strict';
const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');

const ALLOWED_CDNS = new Set([
  'cdn.jsdelivr.net',
  'unpkg.com',
  'cdnjs.cloudflare.com',
  'esm.sh',
  'cdn.skypack.dev',
  'ga.jspm.io',
  'cdn.tailwindcss.com',
  'fonts.googleapis.com',
  'fonts.gstatic.com',
  'ajax.googleapis.com',
  'code.jquery.com',
  'd3js.org',
  'threejs.org'
]);

const STATIC_MIME = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.cjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.txt': 'text/plain; charset=utf-8',
  '.md': 'text/markdown; charset=utf-8',
  '.xml': 'application/xml; charset=utf-8',
  '.csv': 'text/csv; charset=utf-8',
  '.tsv': 'text/tab-separated-values; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.avif': 'image/avif',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
  '.ico': 'image/x-icon',
  '.mp3': 'audio/mpeg',
  '.wav': 'audio/wav',
  '.ogg': 'audio/ogg',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.wasm': 'application/wasm',
  '.glb': 'model/gltf-binary',
  '.gltf': 'model/gltf+json',
  '.bin': 'application/octet-stream',
  '.hdr': 'application/octet-stream',
  '.obj': 'text/plain; charset=utf-8',
  '.mtl': 'text/plain; charset=utf-8',
  '.glsl': 'text/plain; charset=utf-8',
  '.vert': 'text/plain; charset=utf-8',
  '.frag': 'text/plain; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8'
};

const CDN_ORIGINS = [...ALLOWED_CDNS].map(h => 'https://' + h).join(' ');

function buildPreviewCsp({ allowCdn = true, selfOrigin = false, script = true } = {}) {
  const self = selfOrigin ? "'self' " : '';
  const baseUri = selfOrigin ? "'self'" : "'none'";
  if (!allowCdn) {
    const scriptSrc = script
      ? (selfOrigin ? "'self' 'unsafe-inline' 'wasm-unsafe-eval' blob:" : "'unsafe-inline'")
      : "'none'";
    const parts = [
      "default-src 'none'",
      'base-uri ' + baseUri,
      "form-action 'none'",
      'img-src ' + self + 'data: blob:',
      'media-src ' + self + 'data: blob:',
      'font-src ' + self + 'data:',
      'style-src ' + self + "'unsafe-inline'",
      'script-src ' + scriptSrc
    ];
    if (selfOrigin) {
      parts.push("worker-src 'self' blob:", "connect-src 'self' data: blob:");
    }
    return parts.join('; ');
  }
  const scriptSrc = script
    ? self + "'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: data: " + CDN_ORIGINS
    : "'none'";
  return [
    "default-src 'none'",
    'base-uri ' + baseUri,
    "form-action 'none'",
    'img-src ' + self + 'data: blob: ' + CDN_ORIGINS,
    'media-src ' + self + 'data: blob: ' + CDN_ORIGINS,
    'font-src ' + self + 'data: ' + CDN_ORIGINS,
    'style-src ' + self + "'unsafe-inline' " + CDN_ORIGINS,
    'script-src ' + scriptSrc,
    'worker-src ' + self + 'blob: ' + CDN_ORIGINS,
    'connect-src ' + self + 'data: blob: ' + CDN_ORIGINS
  ].join('; ');
}

function isLocalAssetRef(raw) {
  const v = String(raw || '').trim();
  if (!v || v.startsWith('#') || v.startsWith('//')) return false;
  if (/^(?:https?|data|blob|mailto|tel|javascript|about):/i.test(v)) return false;
  return true;
}

function htmlReferencesLocalAssets(source) {
  if (typeof source !== 'string' || !source) return false;
  const attrRe = /<(?:script|link|img|source|video|audio|embed|object|track)\b[^>]*\b(?:src|href|data|poster)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s>"']+))/gi;
  let m;
  while ((m = attrRe.exec(source))) {
    const val = m[1] ?? m[2] ?? m[3] ?? '';
    const tag = m[0].slice(1, m[0].search(/[\s>]/));
    if (tag.toLowerCase() === 'link' && !/rel\s*=\s*["']?(?:stylesheet|modulepreload|preload|icon|shortcut\s+icon|apple-touch-icon)/i.test(m[0])) continue;
    if (isLocalAssetRef(val)) return true;
  }
  const importMapRe = /<script\b[^>]*type\s*=\s*["']?importmap["']?[^>]*>([\s\S]*?)<\/script>/gi;
  while ((m = importMapRe.exec(source))) {
    try {
      const map = JSON.parse(m[1]);
      for (const table of [map?.imports, ...Object.values(map?.scopes || {})]) {
        if (!table || typeof table !== 'object') continue;
        for (const target of Object.values(table)) {
          if (typeof target === 'string' && isLocalAssetRef(target)) return true;
        }
      }
    } catch {}
  }
  if (/(?:^|[;\s{(>])(?:import|export)\s+(?:[\s\S]*?\s+from\s+)?["'](?:\.\.?\/|\/)[^"']+["']/m.test(source)) return true;
  if (/\bimport\s*\(\s*["'](?:\.\.?\/|\/)[^"']+["']\s*\)/.test(source)) return true;
  if (/\b(?:fetch|\.loadAsync|\.load)\s*\(\s*["']([^"']+)["']/.test(source)) {
    const callRe = /\b(?:fetch|\.loadAsync|\.load)\s*\(\s*["']([^"']+)["']/g;
    while ((m = callRe.exec(source))) {
      const val = m[1];
      if (isLocalAssetRef(val) && (/^(?:\.\.?\/|\/)/.test(val) || /\.[a-z0-9]{1,8}(?:[?#]|$)/i.test(val))) return true;
    }
  }
  const cssUrlRe = /url\(\s*["']?([^"')]+)["']?\s*\)/gi;
  while ((m = cssUrlRe.exec(source))) {
    if (isLocalAssetRef(m[1])) return true;
  }
  return false;
}

function injectPreviewHead(html, headSnippet) {
  const src = String(html || '');
  const snippet = String(headSnippet || '');
  const hasDoctype = /^\s*<!doctype\b/i.test(src);
  const headMatch = src.match(/<head(?:\s[^>]*)?>/i);
  const bodyIdx = src.search(/<body(?:\s|>)/i);
  if (headMatch && (bodyIdx === -1 || headMatch.index < bodyIdx)) {
    const idx = headMatch.index + headMatch[0].length;
    const out = src.slice(0, idx) + snippet + src.slice(idx);
    return hasDoctype ? out : '<!doctype html>' + out;
  }
  const htmlMatch = src.match(/<html(?:\s[^>]*)?>/i);
  if (htmlMatch && (bodyIdx === -1 || htmlMatch.index < bodyIdx)) {
    const idx = htmlMatch.index + htmlMatch[0].length;
    const out = src.slice(0, idx) + '<head>' + snippet + '</head>' + src.slice(idx);
    return hasDoctype ? out : '<!doctype html>' + out;
  }
  const doctypeMatch = src.match(/^\s*<!doctype\b[^>]*>/i);
  if (doctypeMatch) {
    const idx = doctypeMatch[0].length;
    return src.slice(0, idx) + '<head>' + snippet + '</head>' + src.slice(idx);
  }
  return '<!doctype html><head>' + snippet + '</head>' + src;
}

const BLOCKED_SEG = /^(?:\.|node_modules$|__pycache__$|venv$|credentials(?:\.|$)|secrets?(?:\.|$)|id_(?:rsa|ed25519)|(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$))|[. ]$|[<>:"|?*\x00-\x1f]|\.(?:pem|pfx|key|kdbx)$/i;
const within = (base, file) => file === base || file.startsWith(base + path.sep);

function isLoopbackHost(hostname) {
  const h = String(hostname || '').toLowerCase();
  return h === '127.0.0.1' || h === 'localhost';
}

function isAllowedRequestUrl(rawUrl, allowCdn = false) {
  if (typeof rawUrl !== 'string' || !rawUrl) return false;
  if (rawUrl === 'about:blank' || rawUrl.startsWith('data:') || rawUrl.startsWith('blob:')) return true;
  let parsed;
  try { parsed = new URL(rawUrl); } catch { return false; }
  if (parsed.username || parsed.password) return false;
  if (parsed.protocol === 'http:' && isLoopbackHost(parsed.hostname)) {
    const port = parsed.port || '80';
    return port !== '8090';
  }
  if (allowCdn && parsed.protocol === 'https:') {
    return ALLOWED_CDNS.has(parsed.hostname.toLowerCase());
  }
  return false;
}

async function validateTarget(root, args, resolveFile) {
  const hasPath = typeof args?.path === 'string' && args.path.trim().length > 0;
  const hasUrl = typeof args?.url === 'string' && args.url.trim().length > 0;
  if (hasPath === hasUrl) throw Error('Provide either a project HTML path or a loopback URL.');
  if (hasPath) {
    const rel = args.path.trim();
    if (!/\.html?$/i.test(rel)) throw Error('inspect_preview path must be an .html or .htm file.');
    await resolveFile(root, rel);
    return { kind: 'file', path: rel.replaceAll('\\', '/') };
  }
  let parsed;
  try { parsed = new URL(args.url.trim()); } catch { throw Error('Provide a valid loopback URL.'); }
  if (parsed.protocol !== 'http:' || !isLoopbackHost(parsed.hostname) || parsed.username || parsed.password) {
    throw Error('inspect_preview URL must use http://127.0.0.1 or http://localhost without credentials.');
  }
  const port = parsed.port || '80';
  if (port === '8090') throw Error('Cannot inspect Wizza Desktop itself (port 8090).');
  return { kind: 'url', url: parsed.href };
}

async function resolveStaticAsset(root, relPath) {
  if (typeof relPath !== 'string' || !relPath || relPath.length > 512) return null;
  const parts = relPath.split('/').filter(Boolean);
  if (!parts.length || parts.some(p => BLOCKED_SEG.test(p))) return null;
  const ext = path.extname(parts.at(-1)).toLowerCase();
  if (!Object.hasOwn(STATIC_MIME, ext)) return null;
  let file = root;
  for (let i = 0; i < parts.length; i++) {
    file = path.join(file, parts[i]);
    if (!within(root, file)) return null;
    let stat;
    try { stat = await fs.lstat(file); } catch { return null; }
    if (stat.isSymbolicLink()) return null;
    const isDir = i < parts.length - 1;
    if (isDir ? !stat.isDirectory() : (!stat.isFile() || stat.nlink !== 1)) return null;
    const real = await fs.realpath(file).catch(() => null);
    if (!real || !within(root, real)) return null;
  }
  return { file, mime: STATIC_MIME[ext] };
}

async function createProjectStaticServer(root, resolveFile, options = {}) {
  const realRoot = await fs.realpath(root);
  const drafts = options.drafts instanceof Map ? options.drafts : null;
  const transformHtml = typeof options.transformHtml === 'function' ? options.transformHtml : null;
  const getCsp = typeof options.getCsp === 'function' ? options.getCsp : null;
  const sendHtml = (req, res, raw, reqPath) => {
    const body = transformHtml ? transformHtml(raw, reqPath) : raw;
    const headers = { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
    const csp = getCsp ? getCsp() : (typeof options.csp === 'string' ? options.csp : '');
    if (csp) headers['Content-Security-Policy'] = csp;
    res.writeHead(200, headers);
    res.end(req.method === 'HEAD' ? undefined : Buffer.from(body, 'utf8'));
  };
  const server = http.createServer(async (req, res) => {
    try {
      if (req.method !== 'GET' && req.method !== 'HEAD') {
        res.writeHead(405);
        res.end();
        return;
      }
      const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
      let pathname;
      try { pathname = decodeURIComponent(reqUrl.pathname); } catch { res.writeHead(400); res.end(); return; }
      if (pathname === '/' || pathname === '') pathname = '/index.html';
      if (pathname.includes('\\') || pathname.includes('\0') || pathname.includes('..')) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      if (drafts && pathname.startsWith('/__wizza_draft__/')) {
        const key = pathname.slice('/__wizza_draft__/'.length);
        if (/^[A-Za-z0-9._-]{1,80}\.html?$/i.test(key) && drafts.has(key)) {
          sendHtml(req, res, drafts.get(key), pathname);
          return;
        }
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const rel = pathname.replace(/^\/+/, '');
      const asset = await resolveStaticAsset(realRoot, rel);
      if (!asset) {
        if (resolveFile && /\.html?$/i.test(rel)) {
          try {
            const safe = await resolveFile(realRoot, rel);
            const raw = await fs.readFile(safe, 'utf8');
            sendHtml(req, res, raw, pathname);
            return;
          } catch {}
        }
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      if (asset.mime.startsWith('text/html')) {
        const raw = await fs.readFile(asset.file, 'utf8');
        sendHtml(req, res, raw, pathname);
        return;
      }
      const buf = await fs.readFile(asset.file);
      res.writeHead(200, {
        'Content-Type': asset.mime,
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff'
      });
      res.end(req.method === 'HEAD' ? undefined : buf);
    } catch {
      res.writeHead(500);
      res.end('Server error');
    }
  });
  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  const addr = server.address();
  return {
    url: 'http://127.0.0.1:' + addr.port,
    close: () => new Promise(resolve => {
      server.closeAllConnections?.();
      server.close(() => resolve());
    })
  };
}

function clampInt(value, fallback, min, max) {
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function analyzeBitmap(img) {
  const size = img.getSize();
  const png = img.toPNG();
  const hash = crypto.createHash('sha256').update(png).digest('hex');
  const buf = img.toBitmap();
  let nonBlankRatio = 1;
  if (buf && buf.length >= 4) {
    const stride = Math.max(4, Math.floor(buf.length / (4 * 4000)) * 4);
    const r0 = buf[0], g0 = buf[1], b0 = buf[2];
    let total = 0, diff = 0;
    for (let i = 0; i + 3 < buf.length; i += stride) {
      total++;
      if (Math.abs(buf[i] - r0) + Math.abs(buf[i + 1] - g0) + Math.abs(buf[i + 2] - b0) > 12) diff++;
    }
    nonBlankRatio = total ? Number((diff / total).toFixed(4)) : 0;
  }
  return { width: size.width, height: size.height, sha256: hash, nonBlankRatio };
}

function delay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const t = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve(); }, ms);
    const onAbort = () => { clearTimeout(t); reject(signal.reason); };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function runAction(wc, win, step, lastShot, signal) {
  const type = String(step?.type || '').toLowerCase();
  const sel = typeof step?.selector === 'string' ? step.selector : '';
  const js = (fn, arg) => wc.executeJavaScript(`(${fn.toString()})(${JSON.stringify(arg)})`, true);
  if (type === 'wait') {
    const ms = clampInt(step.ms, 250, 10, 2500);
    await delay(ms, signal);
    return { type, ok: true, waitedMs: ms };
  }
  if (type === 'set_viewport') {
    const w = clampInt(step.width, 1280, 320, 1920);
    const h = clampInt(step.height, 800, 240, 1440);
    win.setContentSize(w, h);
    await delay(60, signal);
    return { type, ok: true, width: w, height: h };
  }
  if (type === 'capture' || type === 'probe') {
    const img = await wc.capturePage();
    const info = analyzeBitmap(img);
    const changed = lastShot.hash ? lastShot.hash !== info.sha256 : null;
    lastShot.hash = info.sha256;
    return { type, ok: true, ...info, changed };
  }
  if (type === 'scroll') {
    const res = await js((opts) => {
      if (opts.selector) {
        const el = document.querySelector(opts.selector);
        if (!el) return { ok: false, error: 'Selector not found' };
        el.scrollIntoView({ behavior: 'instant', block: 'center' });
        return { ok: true, scrollY: Math.round(window.scrollY) };
      }
      window.scrollTo(Number(opts.x) || 0, Number(opts.y) || 0);
      return { ok: true, scrollX: Math.round(window.scrollX), scrollY: Math.round(window.scrollY) };
    }, { selector: sel, x: step.x, y: step.y });
    return { type, ...res };
  }
  if (type === 'press') {
    const key = String(step.key || '').trim();
    if (!key) return { type, ok: false, error: 'Missing key.' };
    wc.sendInputEvent({ type: 'keyDown', keyCode: key });
    wc.sendInputEvent({ type: 'keyUp', keyCode: key });
    await delay(40, signal);
    return { type, ok: true, key };
  }
  if (!sel) return { type, ok: false, error: 'Missing selector for action ' + type };
  if (type === 'wait_for') {
    const timeout = clampInt(step.timeoutMs, 1500, 100, 4000);
    const end = Date.now() + timeout;
    while (Date.now() < end) {
      signal?.throwIfAborted();
      const found = await js(s => {
        const el = document.querySelector(s);
        if (!el) return false;
        const r = el.getBoundingClientRect();
        const cs = getComputedStyle(el);
        return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none';
      }, sel);
      if (found) return { type, ok: true, selector: sel };
      await delay(100, signal);
    }
    return { type, ok: false, selector: sel, error: 'Timed out waiting for selector.' };
  }
  if (type === 'click') {
    const res = await js(s => {
      const el = document.querySelector(s);
      if (!el) return { ok: false, error: 'Selector not found' };
      el.scrollIntoView({ behavior: 'instant', block: 'center' });
      el.click();
      return { ok: true, tag: el.tagName.toLowerCase(), text: (el.innerText || '').trim().slice(0, 80) };
    }, sel);
    await delay(40, signal);
    return { type, selector: sel, ...res };
  }
  if (type === 'hover') {
    const res = await js(s => {
      const el = document.querySelector(s);
      if (!el) return { ok: false, error: 'Selector not found' };
      el.dispatchEvent(new MouseEvent('mouseenter', { bubbles: true }));
      el.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
      return { ok: true };
    }, sel);
    return { type, selector: sel, ...res };
  }
  if (type === 'fill') {
    const value = String(step.value ?? '');
    const res = await js(({ s, v }) => {
      const el = document.querySelector(s);
      if (!el) return { ok: false, error: 'Selector not found' };
      el.focus();
      const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
      if (setter) setter.call(el, v); else el.value = v;
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      return { ok: true, valueLength: v.length };
    }, { s: sel, v: value });
    return { type, selector: sel, ...res };
  }
  if (type === 'select_option') {
    const value = String(step.value ?? '');
    const res = await js(({ s, v }) => {
      const el = document.querySelector(s);
      if (!el || el.tagName !== 'SELECT') return { ok: false, error: 'Select element not found' };
      el.value = v;
      el.dispatchEvent(new Event('change', { bubbles: true }));
      return { ok: true, value: el.value };
    }, { s: sel, v: value });
    return { type, selector: sel, ...res };
  }
  if (type === 'expect_visible') {
    const res = await js(s => {
      const el = document.querySelector(s);
      if (!el) return { ok: false, error: 'Selector not found' };
      const r = el.getBoundingClientRect();
      const cs = getComputedStyle(el);
      const visible = r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none' && Number(cs.opacity) > 0;
      return { ok: visible, visible, ...(visible ? {} : { error: 'Element is not visible' }) };
    }, sel);
    return { type, selector: sel, ...res };
  }
  if (type === 'expect_text') {
    const expected = String(step.text ?? '');
    const res = await js(({ s, t }) => {
      const el = document.querySelector(s);
      if (!el) return { ok: false, error: 'Selector not found' };
      const actual = (el.innerText ?? el.textContent ?? '').trim();
      const ok = actual.includes(t);
      return { ok, actual: actual.slice(0, 160), ...(ok ? {} : { error: 'Expected text not found' }) };
    }, { s: sel, t: expected });
    return { type, selector: sel, ...res };
  }
  if (type === 'inspect_style') {
    const res = await js(s => {
      const el = document.querySelector(s);
      if (!el) return { ok: false, error: 'Selector not found' };
      const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
      return {
        ok: true,
        rect: { x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height) },
        display: cs.display, position: cs.position, color: cs.color, backgroundColor: cs.backgroundColor,
        fontSize: cs.fontSize, opacity: cs.opacity, overflow: cs.overflow
      };
    }, sel);
    return { type, selector: sel, ...res };
  }
  return { type, ok: false, error: 'Unsupported action type: ' + type };
}

async function inspectPreview(root, args = {}, { signal, resolveFile, BrowserWindow, session } = {}) {
  const target = await validateTarget(root, args, resolveFile);
  const allowCdn = args.allowCdn === true;
  const width = clampInt(args.viewport?.width, 1280, 320, 1920);
  const height = clampInt(args.viewport?.height, 800, 240, 1440);
  const actions = Array.isArray(args.actions) ? args.actions.slice(0, 24) : [];
  let staticServer = null, win = null, ses = null;
  const consoleErrors = [], failedRequests = [], blockedRequests = [];
  const timeoutCtrl = new AbortController();
  const timeoutId = setTimeout(() => timeoutCtrl.abort(Error('Preview inspection timed out.')), 25000);
  const combined = signal ? AbortSignal.any([signal, timeoutCtrl.signal]) : timeoutCtrl.signal;
  const onAbort = () => {
    try { if (win && !win.isDestroyed()) win.destroy(); } catch {}
  };
  combined.addEventListener('abort', onAbort, { once: true });
  try {
    let targetUrl;
    if (target.kind === 'file') {
      staticServer = await createProjectStaticServer(root, resolveFile);
      targetUrl = staticServer.url + '/' + target.path.split('/').map(encodeURIComponent).join('/');
    } else {
      targetUrl = target.url;
    }
    ses = session.fromPartition('wizza-inspect-' + crypto.randomUUID(), { cache: false });
    ses.setPermissionRequestHandler((_wc, _perm, done) => done(false));
    ses.webRequest.onBeforeRequest((details, callback) => {
      if (isAllowedRequestUrl(details.url, allowCdn)) {
        callback({ cancel: false });
      } else {
        if (blockedRequests.length < 20) blockedRequests.push(details.url.slice(0, 200));
        callback({ cancel: true });
      }
    });
    ses.webRequest.onCompleted((details) => {
      if (details.statusCode >= 400 && failedRequests.length < 20) {
        failedRequests.push({ url: details.url.slice(0, 200), status: details.statusCode });
      }
    });
    win = new BrowserWindow({
      show: false, width, height,
      webPreferences: {
        offscreen: true, sandbox: true, nodeIntegration: false, contextIsolation: true,
        session: ses, backgroundThrottling: false
      }
    });
    win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    win.webContents.on('will-navigate', (e, url) => {
      if (!isAllowedRequestUrl(url, allowCdn)) e.preventDefault();
    });
    win.webContents.on('console-message', (details) => {
      const isErr = details?.level === 'error' || details?.level === 3;
      if (isErr && consoleErrors.length < 20) {
        consoleErrors.push(String(details.message || '').slice(0, 300));
      }
    });
    combined.throwIfAborted();
    await win.loadURL(targetUrl);
    combined.throwIfAborted();
    await win.webContents.executeJavaScript(`(() => {
      if (window.__wzInspectInstalled) return;
      window.__wzInspectInstalled = true;
      window.__wzPageErrors = [];
      window.addEventListener('error', e => {
        if (window.__wzPageErrors.length < 20) window.__wzPageErrors.push(String(e.message || e.error || 'Error').slice(0, 300));
      });
      window.addEventListener('unhandledrejection', e => {
        if (window.__wzPageErrors.length < 20) window.__wzPageErrors.push(String(e.reason?.message || e.reason || 'Unhandled rejection').slice(0, 300));
      });
    })()`, true);
    await delay(120, combined);
    const lastShot = { hash: '' };
    const actionResults = [];
    for (const step of actions) {
      combined.throwIfAborted();
      try {
        actionResults.push(await runAction(win.webContents, win, step, lastShot, combined));
      } catch (err) {
        if (combined.aborted) throw err;
        actionResults.push({ type: String(step?.type || ''), ok: false, error: err.message });
      }
    }
    const dom = await win.webContents.executeJavaScript(`(() => {
      const docEl = document.documentElement;
      const vw = window.innerWidth, vh = window.innerHeight;
      const visible = [...document.querySelectorAll('body *')].filter(el => {
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden';
      });
      const interactive = document.querySelectorAll('a[href],button,input,select,textarea,[role=button]').length;
      const brokenImages = [...document.querySelectorAll('img')].filter(img => !img.complete || img.naturalWidth === 0).map(img => img.getAttribute('src') || '(empty)').slice(0, 8);
      const overflowingElements = [];
      for (const el of visible) {
        const r = el.getBoundingClientRect();
        if (r.right > vw + 2) {
          overflowingElements.push({ tag: el.tagName.toLowerCase(), id: el.id || '', right: Math.round(r.right), overflowPx: Math.round(r.right - vw) });
          if (overflowingElements.length >= 8) break;
        }
      }
      const canvases = [...document.querySelectorAll('canvas')];
      let blankCanvasCount = 0;
      for (const c of canvases) {
        if (c.width === 0 || c.height === 0) blankCanvasCount++;
      }
      return {
        title: document.title || '',
        url: location.href,
        viewport: { width: vw, height: vh },
        documentWidth: docEl.scrollWidth,
        documentHeight: docEl.scrollHeight,
        horizontalOverflowPx: Math.max(0, Math.round(docEl.scrollWidth - vw)),
        textLength: (document.body?.innerText || '').trim().length,
        visibleElements: visible.length,
        interactiveElements: interactive,
        brokenImages,
        overflowingElements,
        canvasCount: canvases.length,
        blankCanvasCount,
        pageErrors: window.__wzPageErrors || []
      };
    })()`, true);
    const pageErrors = Array.isArray(dom.pageErrors) ? dom.pageErrors : [];
    delete dom.pageErrors;
    const failedActions = actionResults.filter(r => !r.ok).length;
    const pageHealth = {
      ...dom,
      consoleErrorCount: consoleErrors.length,
      pageErrorCount: pageErrors.length,
      failedRequestCount: failedRequests.length,
      blockedRequestCount: blockedRequests.length
    };
    return {
      ok: failedActions === 0 && consoleErrors.length === 0 && pageErrors.length === 0,
      target: target.kind === 'file' ? target.path : target.url,
      pageHealth,
      consoleErrors,
      pageErrors,
      failedRequests,
      blockedRequests,
      actions: actionResults,
      failedActions
    };
  } finally {
    clearTimeout(timeoutId);
    combined.removeEventListener('abort', onAbort);
    try { if (win && !win.isDestroyed()) win.destroy(); } catch {}
    if (ses) {
      try { ses.webRequest.onBeforeRequest(null); ses.webRequest.onCompleted(null); } catch {}
      try { await ses.clearStorageData(); } catch {}
    }
    if (staticServer) {
      await staticServer.close().catch(() => {});
    }
  }
}

module.exports = {
  ALLOWED_CDNS,
  buildPreviewCsp,
  htmlReferencesLocalAssets,
  injectPreviewHead,
  inspectPreview,
  validateTarget,
  isAllowedRequestUrl,
  createProjectStaticServer
};
