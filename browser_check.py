#!/usr/bin/env python3
"""Checks the multi-threaded package (pkg-threads/) in a real browser, which Deno cannot do
(it cannot share WebAssembly memory with workers). Starts serve.py (cross-origin isolated) and
geckodriver, opens tests/browser/threads.html in headless Firefox through the WebDriver HTTP
protocol (standard library only), and reports: threaded CPU result identical to the
single-threaded one, and both timings. Exit status 1 on failure.

Usage: python3 browser_check.py [size [threads]] [--sync]    (after ./build.sh; geckodriver from PATH or wasm-pack's cache)
"""
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def free_port():
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def wait_port(port, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("localhost", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"nothing listening on port {port}")


def call(port, method, path, body=None):
    req = urllib.request.Request(f"http://localhost:{port}{path}", method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["value"]


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(pos[0]) if pos else 512
    threads = int(pos[1]) if len(pos) > 1 else 0             # 0: navigator.hardwareConcurrency
    sync = "--sync" in sys.argv                              # lee2020FilterSync instead of the promise
    driver = shutil.which("geckodriver") or next(iter(sorted(glob.glob(os.path.expanduser("~/Library/Caches/.wasm-pack/geckodriver-*/geckodriver")) + glob.glob(os.path.expanduser("~/.cache/.wasm-pack/geckodriver-*/geckodriver")))), None)
    if not driver:
        sys.exit("geckodriver not found (run `wasm-pack test --firefox` once, or install it)")
    web, wd = free_port(), free_port()
    # the browser's console (page and workers, panics included) goes to this log
    log_path = os.path.join(HERE, "browser_check.log")
    log = open(log_path, "w")
    procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "serve.py"), str(web)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
             subprocess.Popen([driver, "--port", str(wd)], stdout=log, stderr=subprocess.STDOUT)]
    try:
        wait_port(web)
        wait_port(wd)
        sid = call(wd, "POST", "/session", {"capabilities": {"alwaysMatch": {"browserName": "firefox", "moz:firefoxOptions": {"args": ["-headless"], "prefs": {"devtools.console.stdout.content": True}}}}})["sessionId"]
        try:
            call(wd, "POST", f"/session/{sid}/url", {"url": f"http://localhost:{web}/tests/browser/threads.html?n={n}&threads={threads}&sync={1 if sync else 0}"})
            res = None
            for _ in range(1200):
                res = call(wd, "POST", f"/session/{sid}/execute/sync", {"script": "return window.result;", "args": []})
                if res is not None:
                    break
                time.sleep(0.25)
            if res is None:
                stage = call(wd, "POST", f"/session/{sid}/execute/sync", {"script": "return window.stage;", "args": []})
                res = {"ok": False, "error": f"no result after 300 s; last stage: {stage}"}
        finally:
            call(wd, "DELETE", f"/session/{sid}")
    finally:
        for p in procs:
            p.terminate()
    log.close()
    print(json.dumps(res, indent=1))
    print(f"browser console: {log_path}")
    if not res or not res.get("ok"):
        sys.exit("FAIL")
    print(f"ok: {n}x{n} cpu, 1 thread {res['single_ms']:.0f} ms, {res['threads']} threads {res['threads_ms']:.0f} ms, identical results" + (" (lee2020FilterSync)" if sync else ""))


if __name__ == "__main__":
    main()
