#!/usr/bin/env python3
"""End-to-end check of the demo page (www/) in headless Firefox, driven through WebDriver as
browser_check.py does. For each case it opens a file (the generated example, or a real file sent
to the file input), lets the page pick the dataset, filters, saves (Firefox downloads the file,
since it has no save picker) and checks the saved file with h5ls (HDF5 tools): the filtered
dataset's shape, its lee2020_filter attribute, and in "copy" mode the file's other datasets.

Headless Firefox has no WebGPU adapter, so the filter runs on the CPU (pkg-threads/, the page is
cross-origin isolated). The numbers themselves are checked by h5_check.js.

Usage: python3 demo_check.py [file.h5 [--copy]]    (after ./build.sh; needs geckodriver and h5ls)
       --copy: save the real file in "copy" mode (whole file in memory) instead of "dataset" mode
       --pages DIR: serve DIR (the site the GitHub Pages workflow assembles) as GitHub Pages does,
                    a plain static server without COOP / COEP / CSP headers, and open DIR/demo/www/
                    (not cross-origin isolated: the CPU runs on one thread, from pkg/)
Exit status 1 on failure; the browser console goes to demo_check.log.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

from browser_check import HERE, call, free_port, wait_port

DONE_JS = "const s = document.getElementById('status').textContent; return /^(done|failed|cancelled)/.test(s) ? s : null;"


def find_driver():
    return shutil.which("geckodriver") or next(iter(sorted(glob.glob(os.path.expanduser("~/Library/Caches/.wasm-pack/geckodriver-*/geckodriver")) + glob.glob(os.path.expanduser("~/.cache/.wasm-pack/geckodriver-*/geckodriver")))), None)


class Page:
    def __init__(self, wd, sid):
        self.wd, self.sid = wd, sid

    def js(self, script, *args):
        return call(self.wd, "POST", f"/session/{self.sid}/execute/sync", {"script": script, "args": list(args)})

    def wait(self, script, timeout, what):
        end = time.time() + timeout
        while time.time() < end:
            v = self.js(script)
            if v:
                return v
            time.sleep(0.25)
        raise RuntimeError(f"timed out waiting for {what}; status: {self.js('return document.getElementById(\"status\").textContent')!r}")

    def element(self, css):
        e = call(self.wd, "POST", f"/session/{self.sid}/element", {"using": "css selector", "value": css})
        return next(iter(e.values()))

    def click(self, css):
        call(self.wd, "POST", f"/session/{self.sid}/element/{self.element(css)}/click", {})


def h5ls(path):
    return subprocess.run(["h5ls", "-r", path], capture_output=True, text=True).stdout


def attr(path, dataset):
    out = subprocess.run(["h5dump", "-a", f"{dataset}/lee2020_filter", path], capture_output=True, text=True).stdout
    i, j = out.find('"{'), out.rfind('}"')
    return json.loads(out[i + 1:j + 1].replace('\\"', '"')) if i >= 0 else None


def run_case(page, downloads, name, open_step, mode, expect):
    """Opens, filters and saves one file; returns (ok, message)."""
    for f in os.listdir(downloads):
        os.remove(os.path.join(downloads, f))
    # hide the filter step first: after an earlier case it is still shown (with its "done" status)
    # until the new file is open, and the wait below must not pass on that old state
    page.js("document.getElementById('s-filter').hidden = true; document.getElementById('status').textContent = ''")
    open_step()
    page.wait("return !document.getElementById('s-filter').hidden && document.getElementById('facts').children.length > 0", 120, "the dataset to be picked")
    picked = page.js("return [document.getElementById('facts').children[1].textContent, document.getElementById('coherence').value, document.getElementById('looks').value, document.getElementById('device').value]")
    page.click(f"input[name=mode][value={mode}]")
    t = time.time()
    page.click("#run")
    status = page.wait(DONE_JS, 1800, "the filter to finish")
    secs = time.time() - t
    if not status.startswith("done"):
        return False, f"{name}: {status}"
    # the before / after comparison replaces the two figures, at the previews' size, and the slider
    # moves the divider
    cmp = page.js("""const $ = (id) => document.getElementById(id), r = $('cmp');
        r.value = 250; r.dispatchEvent(new Event('input'));
        return [!$('compare').hidden, $('views').hidden, $('cmp-after').width === $('after').width && $('cmp-after').width > 0,
                $('cmp-stage').style.getPropertyValue('--pos')];""")
    if cmp[:3] != [True, True, True] or cmp[3] != "25.00%":
        return False, f"{name}: before / after comparison not shown or not moving ({cmp})"
    if os.environ.get("DEMO_SCREENSHOT"):
        import base64
        with open(os.environ["DEMO_SCREENSHOT"], "wb") as f:  # Firefox's full-page screenshot
            f.write(base64.b64decode(call(page.wd, "GET", f"/session/{page.sid}/moz/screenshot/full")))
    info = page.js("return document.getElementById('save-info').textContent")
    out_name = page.js("return document.getElementById('out-name').value")
    page.click("#save")
    path = os.path.join(downloads, out_name)
    end = time.time() + 300
    while time.time() < end and not (os.path.exists(path) and not any(f.endswith(".part") for f in os.listdir(downloads))):
        time.sleep(0.25)
    if not os.path.exists(path):
        return False, f"{name}: {out_name} was not saved ({os.listdir(downloads)})"
    listing = h5ls(path)
    a = attr(path, picked[0])
    problems = [w for w in expect if w not in listing]
    if not a or a.get("source_dataset") != picked[0]:
        problems.append("lee2020_filter attribute")
    msg = (f"{name}: {picked[0]} (coherence {picked[1] or 'local'}, L = {picked[2]}, {picked[3]}), mode {mode}: "
           f"{status} in the page, {secs:.1f} s with saving; saved {out_name} ({os.path.getsize(path) / 2**20:.1f} MiB); {info}")
    return not problems, msg + (f"; MISSING: {problems}" if problems else "")


def main():
    args = sys.argv[1:]
    pages = None
    if "--pages" in args:
        i = args.index("--pages")
        pages = os.path.abspath(args[i + 1])
        del args[i:i + 2]
    pos = [a for a in args if not a.startswith("--")]
    real = pos[0] if pos else None
    real_mode = "copy" if "--copy" in sys.argv else "dataset"
    driver = find_driver()
    if not driver or not shutil.which("h5ls"):
        sys.exit("needs geckodriver (run `wasm-pack test --firefox` once) and h5ls (HDF5 tools)")
    downloads = tempfile.mkdtemp(prefix="demo_check_")
    web, wd = free_port(), free_port()
    log_path = os.path.join(HERE, "demo_check.log")
    log = open(log_path, "w")
    server = ([sys.executable, "-m", "http.server", str(web), "--bind", "localhost", "--directory", pages] if pages
              else [sys.executable, os.path.join(HERE, "serve.py"), str(web)])
    page_url = f"http://localhost:{web}/demo/www/" if pages else f"http://localhost:{web}/www/"
    procs = [subprocess.Popen(server, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
             subprocess.Popen([driver, "--port", str(wd)], stdout=log, stderr=subprocess.STDOUT)]
    results = []
    try:
        wait_port(web)
        wait_port(wd)
        prefs = {"devtools.console.stdout.content": True, "browser.download.folderList": 2, "browser.download.dir": downloads,
                 "browser.download.useDownloadDir": True, "browser.download.always_ask_before_handling_new_types": False,
                 "browser.helperApps.neverAsk.saveToDisk": "application/x-hdf5"}
        sid = call(wd, "POST", "/session", {"capabilities": {"alwaysMatch": {"browserName": "firefox", "moz:firefoxOptions": {"args": ["-headless"], "prefs": prefs}}}})["sessionId"]
        page = Page(wd, sid)
        try:
            call(wd, "POST", f"/session/{sid}/url", {"url": page_url})
            env = page.wait("const t = document.getElementById('env').textContent; return t === 'loading…' ? null : t", 60, "the page to load")
            print(f"page: {env}")
            if env.startswith("Could not start"):
                sys.exit("FAIL")
            example = "/science/interferogram/wrappedInterferogram"
            results.append(run_case(page, downloads, "example", lambda: page.click("#example"), "copy",
                                    [example, "/science/interferogram/coherenceMagnitude", "/science/metadata/numberOfRangeLooks"]))
            results.append(run_case(page, downloads, "example", lambda: page.click("#example"), "dataset", [example]))
            if real:
                def upload():
                    call(wd, "POST", f"/session/{sid}/element/{page.element('#file')}/value", {"text": os.path.abspath(real)})
                results.append(run_case(page, downloads, os.path.basename(real), upload, real_mode, []))
        finally:
            call(wd, "DELETE", f"/session/{sid}")
    finally:
        for p in procs:
            p.terminate()
        log.close()
        shutil.rmtree(downloads, ignore_errors=True)
    for ok, msg in results:
        print(("ok   " if ok else "FAIL ") + msg)
    errors = [l for l in open(log_path) if "JavaScript error" in l or "Uncaught" in l]
    for l in errors:
        print("console:", l.rstrip())
    print(f"browser console: {log_path}")
    if errors or not all(ok for ok, _ in results):
        sys.exit("FAIL")


if __name__ == "__main__":
    main()
