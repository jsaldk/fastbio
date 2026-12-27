"""Check the generated site in local, headless Chrome without browser packages."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event, Thread

# An iframe gives Chrome a real narrow layout viewport even when the browser
# clamps the outer window to a minimum width. The test stays outside the app.
CHECK = r"""<!doctype html><meta charset="utf-8"><title>Layout checks</title>
<body><script>
const widths = [360, 390, 430, 1280];
async function check(width) {
  const frame = document.createElement('iframe');
  frame.width = width;
  frame.height = 900;
  frame.style.border = 'none';
  frame.src = '/fastbio/';
  await new Promise(resolve => {
    frame.onload = resolve;
    document.body.append(frame);
  });
  const win = frame.contentWindow, doc = frame.contentDocument;
  function expect(ok, msg) { if (!ok) throw Error(width + 'px: ' + msg) }
  function get(selector) {
    const el = doc.querySelector(selector);
    expect(el && el.getClientRects().length, 'missing or hidden ' + selector);
    return el;
  }
  function fits(where) {
    expect(win.innerWidth === width, 'actual viewport ' + win.innerWidth);
    for (const el of doc.querySelectorAll('html, dialog[open], #dock:not([hidden]), #prompt')) {
      if (!el.getClientRects().length) continue;
      expect(el.scrollWidth <= el.clientWidth + 1,
        where + ' overflow in ' + (el.id || el.tagName) + ': ' + el.scrollWidth + ' > ' + el.clientWidth);
    }
  }
  const tab = id => '.tab[data-id="' + id + '"]';
  const active = id => get(tab(id)).getAttribute('aria-pressed') === 'true';
  await get('.falcon').decode();
  const fonts = await doc.fonts.load('700 36px Barlow');
  expect(fonts.length && fonts.every(f => f.status === 'loaded'), 'Barlow failed to load');
  await doc.fonts.ready;
  expect(active('tools'), 'expected the tools tab at launch');
  fits('tools');
  const input = get('#query');
  input.value = 'mmseqs';
  input.dispatchEvent(new win.Event('input', {bubbles:true}));
  const ids = ['mmseqs-fast-exact', 'mmseqs-fast-pareto'];
  for (const id of ids) {
    get('#results [data-act="add"][data-id="' + id + '"]').click();
    fits(id);
  }
  get('#selection [data-act="prompt"]').click();
  const prompt = get('dialog[open] #prompt').value;
  for (const id of ids) expect(prompt.includes(id), 'review lacks ' + id);
  fits('prompt');
  get('dialog[open] .close').click();
  get('#results [data-act="detail"][data-id="mmseqs-fast"]').click();
  const details = get('dialog[open]').innerText;
  const data = JSON.parse(doc.getElementById('data').textContent);
  const tools = data.items.filter(t => t.kind === 'tool');
  const tool = tools.find(t => t.id === 'mmseqs-fast');
  const cpu = tool.modes.find(m => m.device === 'CPU');
  expect(cpu.parity && /CPU/i.test(details) && /parity/i.test(details) && details.includes(cpu.parity),
         'MMseqs CPU parity evidence unavailable');
  fits('details');
  get('dialog[open] .close').click();
  for (const id of ['games','start','progress','tools']) {
    get(tab(id)).click();
    // Hash navigation re-renders asynchronously.
    for (let i=0; i<100 && !active(id); i++) await new Promise(r => setTimeout(r, 20));
    expect(active(id), 'tab failed to activate: ' + id);
    const results = get('#results').innerText;
    expect(results.trim(), 'empty tab: ' + id);
    if (id === 'progress') {
      const summary = get('#results .trackbox').innerText;
      const tracks = new Set(tools.map(t => t.track));
      expect(doc.querySelectorAll('#results [data-act="track"]').length === tracks.size, 'category count');
      for (const rule of Object.values(data.rules)) {
        expect(summary.includes(rule.name) && summary.includes('/ ' + tools.length), 'missing ' + rule.name);
      }
    }
    fits(id);
  }
  frame.remove();
}
(async () => {
  const result = {passed: []};
  try {
    for (const width of widths) { await check(width); result.passed.push(width) }
  } catch (e) { result.failure = String(e) }
  await fetch('/result', {method:'POST', body:JSON.stringify(result)});
})();
</script>"""


def run(html):
    browser = os.environ.get('CHROME_BIN') or next(
        (path for name in ('google-chrome', 'chromium', 'chromium-browser')
         if (path := shutil.which(name))), None)
    if not browser:
        raise SystemExit('Install Chrome or set CHROME_BIN to run the layout checks')
    # Serve a read-only in-memory copy of only the page and its assets.
    pages = {'/': ('text/html', CHECK.encode()), '/fastbio/': ('text/html', html.read_bytes())}
    for asset, mime in [('falcon.webp', 'image/webp'), ('Barlow.woff', 'font/woff')]:
        pages['/fastbio/' + asset] = (mime, (html.parent / asset).read_bytes())
    completed, result = Event(), {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in pages:
                return self.send_error(404)
            mime, data = pages[self.path]
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != '/result':
                return self.send_error(404)
            result.update(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(204)
            self.end_headers()
            completed.set()

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, tempfile.TemporaryDirectory() as profile:
        Thread(target=server.serve_forever, daemon=True).start()
        cmd = [browser, '--headless', '--disable-background-networking', '--no-first-run',
               '--disable-gpu', '--hide-scrollbars', '--window-size=1440,1024',
               '--user-data-dir=' + profile, f'http://127.0.0.1:{server.server_port}/']
        try:
            with subprocess.Popen(cmd) as chrome:
                try:
                    for _ in range(90):
                        if completed.wait(0.5):
                            break
                        if chrome.poll() is not None:
                            raise RuntimeError(f'Chrome exited early ({chrome.returncode})')
                    else:
                        raise TimeoutError('No browser result within 45 seconds')
                finally:
                    if chrome.poll() is None:
                        chrome.terminate()
                        try:
                            chrome.wait(5)
                        except subprocess.TimeoutExpired:
                            chrome.kill()
        finally:
            server.shutdown()
    for width in result.get('passed', []):
        print(f'{width}px passed: width, assets, both lanes, prompt, CPU parity and tabs')
    if 'failure' in result or result.get('passed') != [360, 390, 430, 1280]:
        raise RuntimeError(result.get('failure', 'Incomplete layout check'))


if __name__ == '__main__':
    run(Path(sys.argv[1] if len(sys.argv) > 1 else 'dist/index.html'))
