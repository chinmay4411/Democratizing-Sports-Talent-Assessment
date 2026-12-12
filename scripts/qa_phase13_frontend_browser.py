"""
Phase 13 Live Browser UI & Console QA Suite (Headless Chrome CDP + Ephemeral Flask Server).

Runs inside an isolated temp SQLite DB & temp Chrome user-data-dir so production data
is untouched while real Vite-built HTML/CSS/JS, canvas rendering, modals, navigation,
file upload, /analyze pipeline, console errors, network statuses, and responsive
layouts are exercised end-to-end in a real Chromium engine.
"""

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import websockets
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from werkzeug.serving import make_server

ROOT = Path(r"C:\code\sports-biomechanics-ai")
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import app as flask_module
from src.database.models import Base
from src.evaluation_logger import EvaluationLogger

LOG_DIR = ROOT / "reports" / "logs"
SHOT_DIR = ROOT / "reports" / "screenshots"
LOG_DIR.mkdir(parents=True, exist_ok=True)
SHOT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class CDPClient:
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.ws = None
        self.msg_id = 0
        self.pending = {}
        self.console_events = []
        self.exceptions = []
        self.http_errors = []
        self._reader_task = None

    async def connect(self):
        self.ws = await websockets.connect(self.ws_url, max_size=50 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._reader())
        await self.send("Page.enable")
        await self.send("Runtime.enable")
        await self.send("DOM.enable")
        await self.send("Network.enable")

    async def _reader(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if "id" in msg and msg["id"] in self.pending:
                    fut = self.pending.pop(msg["id"])
                    if not fut.done():
                        fut.set_result(msg)
                elif "method" in msg:
                    m = msg["method"]
                    p = msg.get("params", {})
                    if m == "Runtime.consoleAPICalled":
                        txt = " ".join(a.get("value", a.get("description", "")) for a in p.get("args", []))
                        self.console_events.append({"type": p.get("type"), "text": txt[:250]})
                    elif m == "Runtime.exceptionThrown":
                        det = p.get("exceptionDetails", {})
                        self.exceptions.append(det.get("text", "") + " " + str(det.get("exception", {}).get("description", ""))[:200])
                    elif m == "Network.responseReceived":
                        resp = p.get("response", {})
                        if resp.get("status", 200) >= 400 and "127.0.0.1" in resp.get("url", ""):
                            self.http_errors.append({"url": resp.get("url"), "status": resp.get("status")})
        except Exception:
            pass

    async def send(self, method: str, params: dict = None):
        self.msg_id += 1
        cid = self.msg_id
        fut = asyncio.get_running_loop().create_future()
        self.pending[cid] = fut
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        res = await asyncio.wait_for(fut, timeout=20.0)
        if "error" in res:
            raise RuntimeError(f"CDP {method} error: {res['error']}")
        return res.get("result", {})

    async def eval_js(self, expr: str):
        res = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            return {"__js_error__": res["exceptionDetails"].get("text", "error")}
        return res.get("result", {}).get("value")

    async def screenshot(self, filename: str):
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        (SHOT_DIR / filename).write_bytes(base64.b64decode(res["data"]))

    async def close(self):
        if self._reader_task:
            self._reader_task.cancel()
        if self.ws:
            await self.ws.close()


async def run_browser_checks(base_url: str, sample_mp4: Path, tag: str = "pre"):
    cdp_port = free_port()
    user_dir = Path(tempfile.mkdtemp(prefix="qa_chrome_"))
    chrome_proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_dir}",
            "--window-size=1440,900",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    ws_url = None
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=1) as resp:
                pages = json.loads(resp.read().decode("utf-8"))
                page_targets = [p for p in pages if p.get("type") == "page"]
                if page_targets:
                    ws_url = page_targets[0]["webSocketDebuggerUrl"]
                    break
        except Exception:
            await asyncio.sleep(0.25)

    if not ws_url:
        chrome_proc.terminate()
        shutil.rmtree(user_dir, ignore_errors=True)
        raise RuntimeError("Headless Chrome CDP failed to expose /json target")

    cdp = CDPClient(ws_url)
    await cdp.connect()

    findings = {"url": f"{base_url}/app", "checks": [], "console_errors": [], "exceptions": [], "http_errors": []}

    def rec(name, ok, detail):
        findings["checks"].append({"feature": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    try:
        # 1. Navigate & Wait for init
        await cdp.send("Page.navigate", {"url": f"{base_url}/app"})
        await asyncio.sleep(2.5)
        title = await cdp.eval_js("document.title")
        kpis = await cdp.eval_js("""(() => {
            const hasInk = (id) => {
                const c = document.getElementById(id);
                if (!c || !c.width || !c.height) return false;
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
                return n > 50;
            };
            return {
                athletes: document.getElementById('overview-val-athletes').textContent,
                sessions: document.getElementById('overview-val-sessions').textContent,
                avg: document.getElementById('overview-val-avg-score').textContent,
                bread: document.getElementById('active-breadcrumb-title').textContent,
                progInk: hasInk('overview-progression-canvas')
            };
        })()""")
        rec("overview_initial_load", bool(title) and "BIOMEX" in str(title), str(kpis))
        await cdp.screenshot(f"ui_{tag}_1_overview.png")

        # 2. Refresh Data & Sidebar Toggle
        await cdp.eval_js("document.getElementById('btn-overview-refresh').click()")
        await asyncio.sleep(0.5)
        await cdp.eval_js("document.getElementById('btn-toggle-sidebar').click()")
        collapsed = await cdp.eval_js("document.getElementById('app-sidebar').classList.contains('collapsed')")
        await cdp.eval_js("document.getElementById('btn-toggle-sidebar').click()")
        rec("sidebar_collapse_toggle", bool(collapsed), f"collapsed_toggled={collapsed}")

        # 3. Auth Modal Test (Sign In button -> Tabs -> Submit)
        await cdp.eval_js("document.getElementById('btn-topbar-user').click()")
        await asyncio.sleep(0.2)
        auth_open = await cdp.eval_js("document.getElementById('modal-auth').classList.contains('open')")
        await cdp.eval_js("document.getElementById('btn-auth-tab-register').click()")
        await asyncio.sleep(0.2)
        role_vis = await cdp.eval_js("getComputedStyle(document.getElementById('group-auth-role')).display")
        await cdp.eval_js("""
            document.getElementById('input-auth-email').value = 'qa_ui_user@test.com';
            document.getElementById('input-auth-password').value = 'TestPass123!';
            document.getElementById('btn-submit-auth').click();
        """)
        await asyncio.sleep(0.8)
        user_label_after = await cdp.eval_js("document.getElementById('user-display-label').textContent")
        auth_still_open = await cdp.eval_js("document.getElementById('modal-auth').classList.contains('open')")
        await cdp.eval_js("document.getElementById('btn-close-auth-modal').click()")
        rec("auth_modal_workflow", bool(auth_open) and role_vis != "none" and not auth_still_open,
            f"open={auth_open}, role_display={role_vis}, still_open={auth_still_open}, label={user_label_after}")

        # 4. Athletes View: Create Athlete & Select for Live Monitor
        await cdp.eval_js("document.getElementById('nav-btn-athletes').click()")
        await cdp.eval_js("document.getElementById('btn-open-create-athlete').click()")
        await asyncio.sleep(0.2)
        await cdp.eval_js("""
            document.getElementById('ath-input-name').value = 'QA Browser Runner';
            document.getElementById('ath-input-sport').value = 'long_jump';
            document.getElementById('ath-input-height').value = '184';
            document.getElementById('ath-input-weight').value = '76';
            document.getElementById('form-create-athlete').dispatchEvent(new Event('submit', {cancelable: true}));
        """)
        await asyncio.sleep(0.8)
        roster_text = await cdp.eval_js("document.getElementById('tbody-athletes-roster').innerText")
        rec("create_athlete_and_roster", "QA Browser Runner" in (roster_text or ""), f"in_roster={'QA Browser Runner' in (roster_text or '')}")

        # Click 'Select for Live Monitor'
        await cdp.eval_js("document.querySelector('.btn-select-ath')?.click()")
        await asyncio.sleep(0.3)
        live_state = await cdp.eval_js("""({
            bread: document.getElementById('active-breadcrumb-title').textContent,
            osd: document.getElementById('osd-active-athlete').textContent,
            speed: document.getElementById('live-speed-val').textContent,
            recDisabled: document.getElementById('btn-start-record').disabled
        })""")
        rec("live_monitoring_controls_state", live_state["bread"] == "LIVE MONITORING" and "QA BROWSER RUNNER" in live_state["osd"], str(live_state))

        # Test Flip Camera Feed button existence/behavior
        await cdp.eval_js("document.getElementById('btn-cam-switch-mode').click()")

        # 5. Video Analysis Studio + REAL File Upload + High Jump Toggle
        await cdp.eval_js("document.getElementById('nav-btn-video-analysis').click()")
        await asyncio.sleep(0.3)
        await cdp.eval_js("document.getElementById('btn-studio-sport-hj').click()")
        await asyncio.sleep(0.2)
        hj_demo_val = await cdp.eval_js("document.getElementById('studio-predicted-val').textContent")
        await cdp.eval_js("document.getElementById('btn-studio-sport-lj').click()")
        await asyncio.sleep(0.2)

        # Upload real clip into #studio-file-input via CDP DOM.setFileInputFiles
        doc = await cdp.send("DOM.getDocument")
        inp = await cdp.send("DOM.querySelector", {"nodeId": doc["root"]["nodeId"], "selector": "#studio-file-input"})
        await cdp.send("DOM.setFileInputFiles", {"nodeId": inp["nodeId"], "files": [str(sample_mp4)]})
        await asyncio.sleep(0.4)
        selected_txt = await cdp.eval_js("document.getElementById('studio-dropzone-text').textContent")

        # Execute real Long Jump analysis via UI click & poll until step 4 is done (or 20s timeout)
        await cdp.eval_js("document.getElementById('btn-run-full-analysis').click()")
        for _ in range(40):
            await asyncio.sleep(0.5)
            done = await cdp.eval_js("document.getElementById('studio-step-4')?.classList.contains('done')")
            if done:
                break
        await asyncio.sleep(0.4)
        lj_real = await cdp.eval_js("""(() => {
            const hasInk = (id) => {
                const c = document.getElementById(id);
                if (!c || !c.width || !c.height) return false;
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
                return n > 50;
            };
            return {
                score: document.getElementById('studio-score-num').textContent,
                grade: document.getElementById('studio-score-grade').textContent,
                desc: document.getElementById('studio-score-desc').textContent,
                pred: document.getElementById('studio-predicted-val').textContent,
                metricsCount: document.getElementById('studio-metrics-grid').children.length,
                drillsText: document.getElementById('studio-drills-list').innerText,
                comInk: hasInk('studio-com-canvas'),
                radarInk: hasInk('studio-radar-canvas')
            };
        })()""")
        await cdp.screenshot(f"ui_{tag}_2_studio_lj_real.png")
        lj_complete = (
            isinstance(lj_real, dict)
            and lj_real.get("metricsCount", 0) == 6
            and "AI Estimate" in str(lj_real.get("desc", ""))
            and "undefined" not in str(lj_real.get("grade", "")).lower()
            and "N/A" not in str(lj_real.get("grade", ""))
            and bool(lj_real.get("comInk"))
            and bool(lj_real.get("radarInk"))
        )
        rec("video_studio_real_upload_lj", lj_complete, f"selected={selected_txt}, result={lj_real}")

        # Now switch to High Jump & analyze the clip as High Jump!
        await cdp.eval_js("document.getElementById('btn-studio-sport-hj').click()")
        await asyncio.sleep(0.2)
        await cdp.eval_js("document.getElementById('btn-run-full-analysis').click()")
        for _ in range(40):
            await asyncio.sleep(0.5)
            done = await cdp.eval_js("document.getElementById('studio-step-4')?.classList.contains('done')")
            if done:
                break
        await asyncio.sleep(0.4)
        hj_real = await cdp.eval_js("""({
            label: document.getElementById('studio-predicted-label').textContent,
            pred: document.getElementById('studio-predicted-val').textContent,
            desc: document.getElementById('studio-score-desc').textContent,
            metricsCount: document.getElementById('studio-metrics-grid').children.length
        })""")
        rec("video_studio_real_upload_hj",
            isinstance(hj_real, dict) and hj_real.get("pred") != "2.15 m" and "AI Estimate" in str(hj_real.get("desc", "")) and hj_real.get("metricsCount") == 6,
            f"hj_demo={hj_demo_val}, real={hj_real}")

        # 5b. Case C Invalid Video Upload in UI -> must show visible error banner (not silent Demo fallback!)
        bad_mp4 = sample_mp4.with_name("bad_corrupt_ui.mp4")
        bad_mp4.write_bytes(b"NOT_A_REAL_VIDEO_STREAM")
        doc2 = await cdp.send("DOM.getDocument")
        inp2 = await cdp.send("DOM.querySelector", {"nodeId": doc2["root"]["nodeId"], "selector": "#studio-file-input"})
        await cdp.send("DOM.setFileInputFiles", {"nodeId": inp2["nodeId"], "files": [str(bad_mp4)]})
        await asyncio.sleep(0.2)
        await cdp.eval_js("document.getElementById('btn-run-full-analysis').click()")
        await asyncio.sleep(1.5)
        err_ui = await cdp.eval_js("""({
            vis: getComputedStyle(document.getElementById('studio-error-banner')).display,
            txt: document.getElementById('studio-error-banner').textContent
        })""")
        rec("video_studio_invalid_video_error_banner", err_ui.get("vis") != "none" and "Error" in str(err_ui.get("txt", "")), str(err_ui))

        # 6. Performance Analytics View (check BOTH canvases + real DB table cells, NO Alex Powell / 9.10 dummy!)
        await cdp.eval_js("document.getElementById('nav-btn-performance-analytics').click()")
        await asyncio.sleep(0.5)
        analytics = await cdp.eval_js("""(() => {
            const hasInk = (id) => {
                const c = document.getElementById(id);
                if (!c || !c.width || !c.height) return false;
                const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
                return n > 50;
            };
            return {
                scoreInk: hasInk('analytics-score-canvas'),
                anglesInk: hasInk('analytics-angles-canvas'),
                tableText: document.getElementById('tbody-analytics-trials').innerText
            };
        })()""")
        await cdp.screenshot(f"ui_{tag}_3_analytics.png")
        has_fake_dummy = ("Alex Powell" in str(analytics.get("tableText", ""))) or ("9.10 m/s" in str(analytics.get("tableText", "")))
        rec("analytics_view_charts_and_real_data",
            bool(analytics.get("scoreInk")) and bool(analytics.get("anglesInk")) and not has_fake_dummy,
            f"scoreInk={analytics.get('scoreInk')}, anglesInk={analytics.get('anglesInk')}, has_fake_dummy={has_fake_dummy}, rows={str(analytics.get('tableText',''))[:180]}")

        # 7. Training Sessions & Reports View
        await cdp.eval_js("document.getElementById('nav-btn-training-sessions').click()")
        await cdp.eval_js("document.getElementById('btn-refresh-sessions').click()")
        await cdp.eval_js("document.getElementById('nav-btn-reports').click()")
        await cdp.eval_js("document.getElementById('btn-export-all-reports').click()")

        # 8. Settings View (Save Settings persistence/feedback)
        await cdp.eval_js("document.getElementById('nav-btn-settings').click()")
        await cdp.eval_js("""
            document.getElementById('settings-ppm-input').value = '155';
            document.getElementById('btn-save-settings').click();
        """)
        await asyncio.sleep(0.3)
        saved_ls = await cdp.eval_js("localStorage.getItem('biomex_settings')")
        rec("settings_save_action", bool(saved_ls) and "155" in (saved_ls or ""), f"localStorage={saved_ls}")

        # 9. Responsive Mobile Check (390x844)
        await cdp.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
        await cdp.eval_js("document.getElementById('nav-btn-overview').click()")
        await asyncio.sleep(0.4)
        mob = await cdp.eval_js("({scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth})")
        await cdp.screenshot(f"ui_{tag}_4_mobile.png")
        rec("mobile_390_layout", mob["scrollW"] <= mob["innerW"] + 20, str(mob))

        findings["console_errors"] = [e for e in cdp.console_events if e["type"] in ("error", "warning")]
        findings["exceptions"] = cdp.exceptions
        findings["http_errors"] = cdp.http_errors
    finally:
        await cdp.close()
        chrome_proc.terminate()
        try:
            chrome_proc.wait(timeout=5)
        except Exception:
            chrome_proc.kill()
        shutil.rmtree(user_dir, ignore_errors=True)

    return findings


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "pre"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_path = Path(td)
        # Isolated temp DB & uploads & outputs
        db_file = td_path / "ui_test.db"
        engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        orig_sl = flask_module.SessionLocal
        orig_el = flask_module.eval_logger
        orig_up = flask_module.app.config["UPLOAD_FOLDER"]
        orig_out = flask_module.OUTPUT_FOLDER
        orig_kp = flask_module.KEYPOINTS_DIR

        up_dir = td_path / "uploads"
        out_dir = td_path / "output"
        kp_dir = td_path / "keypoints"
        up_dir.mkdir()
        out_dir.mkdir()
        kp_dir.mkdir()

        flask_module.SessionLocal = TestSession
        flask_module.eval_logger = EvaluationLogger(db_file)
        flask_module.app.config["UPLOAD_FOLDER"] = str(up_dir)
        flask_module.OUTPUT_FOLDER = str(out_dir)
        flask_module.KEYPOINTS_DIR = kp_dir

        # Create quick 35-frame real MP4 slice from valid webcam video (has clear athlete pose)
        sample_mp4 = td_path / "ui_sample_jump.mp4"
        cap = cv2.VideoCapture(str(ROOT / "uploads" / "20261023_000651_live_recorded.webm"))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 16.58
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        vw = cv2.VideoWriter(str(sample_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        for i in range(60):
            ret, frm = cap.read()
            if not ret:
                break
            if i >= 25:
                vw.write(frm)
        cap.release()
        vw.release()

        port = free_port()
        srv = make_server("127.0.0.1", port, flask_module.app, threaded=True)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            findings = asyncio.run(run_browser_checks(f"http://127.0.0.1:{port}", sample_mp4, tag=tag))
            out_path = LOG_DIR / f"qa_phase13_frontend_{tag}.json"
            out_path.write_text(json.dumps(findings, indent=2), encoding="utf-8")
            print(f"\nSaved {out_path}")
        finally:
            try:
                srv.server_close()
            except Exception:
                pass
            flask_module.SessionLocal = orig_sl
            flask_module.eval_logger = orig_el
            flask_module.app.config["UPLOAD_FOLDER"] = orig_up
            flask_module.OUTPUT_FOLDER = orig_out
            flask_module.KEYPOINTS_DIR = orig_kp
            engine.dispose()


if __name__ == "__main__":
    main()

