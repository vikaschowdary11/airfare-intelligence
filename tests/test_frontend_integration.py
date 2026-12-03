"""Frontend static, HTTP/CORS, and real browser end-to-end integration tests."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest
import websockets

EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(port: int, proc: subprocess.Popen) -> None:
    for _ in range(60):
        if proc.poll() is not None:
            err = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
            raise RuntimeError(f"API exited early (code={proc.returncode}): {err}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200:
                return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"API on port {port} did not become healthy in time.")


def test_frontend_dom_ids_syntax_and_safety() -> None:
    """Verify JS syntax, DOM ID parity, safe DOM usage, and required API paths."""
    html = Path("frontend/index.html").read_text(encoding="utf-8")
    api_js = Path("frontend/js/api.js").read_text(encoding="utf-8")
    charts_js = Path("frontend/js/charts.js").read_text(encoding="utf-8")
    app_js = Path("frontend/js/app.js").read_text(encoding="utf-8")
    combined_js = "\n".join([api_js, charts_js, app_js])

    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', combined_js))
    js_ids |= set(re.findall(r'createOrReplaceChart\("([^"]+)"', combined_js))
    assert not (js_ids - html_ids), f"Missing DOM IDs: {js_ids - html_ids}"

    assert ".innerHTML" not in combined_js

    for endpoint in ("/health", "/metadata", "/predict", "/predict/batch", "/insights"):
        assert endpoint in api_js

    node_bin = shutil.which("node")
    if node_bin:
        for js_file in ("frontend/js/api.js", "frontend/js/charts.js", "frontend/js/app.js"):
            proc = subprocess.run([node_bin, "--check", js_file], capture_output=True, text=True)
            assert proc.returncode == 0, f"Syntax check failed for {js_file}: {proc.stderr}"


def test_frontend_assets_and_cors_integration() -> None:
    """Serve frontend and FastAPI together over HTTP and verify CORS & all frontend-used endpoints."""
    api_port = _free_port()
    fe_port = _free_port()
    env = {
        **os.environ,
        "ALLOWED_ORIGINS": f"http://127.0.0.1:{fe_port},http://127.0.0.1:5500",
    }
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port), "--log-level", "warning"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    fe_proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(fe_port), "--directory", "frontend", "--bind", "127.0.0.1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_health(api_port, api_proc)

        for asset in ("/", "/css/style.css", "/js/api.js", "/js/charts.js", "/js/app.js"):
            resp = httpx.get(f"http://127.0.0.1:{fe_port}{asset}", timeout=5.0)
            assert resp.status_code == 200

        origin = {"Origin": f"http://127.0.0.1:{fe_port}"}
        health = httpx.get(f"http://127.0.0.1:{api_port}/health", headers=origin)
        assert health.status_code == 200
        assert health.headers.get("access-control-allow-origin") == f"http://127.0.0.1:{fe_port}"

        ins = httpx.get(f"http://127.0.0.1:{api_port}/insights", headers=origin).json()
        assert len(ins["model_comparison"]) == 4
        assert len(ins["top_feature_importance"]) >= 10
        assert len(ins["cabin_class_errors"]) == 2
        assert len(ins["airline_errors"]) == 6
        assert len(ins["fare_bracket_errors"]) == 5
    finally:
        api_proc.terminate()
        fe_proc.terminate()
        api_proc.wait(timeout=5)
        fe_proc.wait(timeout=5)


async def _cdp_eval(ws, msg_id: int, expression: str):
    await ws.send(
        json.dumps(
            {
                "id": msg_id,
                "method": "Runtime.evaluate",
                "params": {"expression": expression, "awaitPromise": True, "returnByValue": True},
            }
        )
    )
    while True:
        raw = await ws.recv()
        msg = json.loads(raw)
        if msg.get("id") == msg_id:
            if "exceptionDetails" in msg.get("result", {}):
                raise RuntimeError(f"JS exception: {msg['result']['exceptionDetails']}")
            return msg["result"].get("result", {}).get("value")


async def _run_real_edge_e2e(cdp_ws_url: str, api_port: int, fe_port: int, api_proc_holder: list, api_env: dict):
    async with websockets.connect(cdp_ws_url, max_size=8_000_000) as ws:
        msg_seq = 0

        def next_id():
            nonlocal msg_seq
            msg_seq += 1
            return msg_seq

        await ws.send(json.dumps({"id": next_id(), "method": "Runtime.enable"}))
        await ws.send(json.dumps({"id": next_id(), "method": "Page.enable"}))
        await ws.send(
            json.dumps(
                {
                    "id": next_id(),
                    "method": "Emulation.setDeviceMetricsOverride",
                    "params": {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False},
                }
            )
        )

        target_url = f"http://127.0.0.1:{fe_port}/?api=http://127.0.0.1:{api_port}"
        await ws.send(json.dumps({"id": next_id(), "method": "Page.navigate", "params": {"url": target_url}}))

        for _ in range(40):
            ready = await _cdp_eval(
                ws,
                next_id(),
                """(() => ({
                    status: document.getElementById('apiStatusText')?.textContent,
                    airlines: document.getElementById('airline')?.options?.length || 0,
                    kpiMae: document.getElementById('kpiMae')?.textContent,
                    specModel: document.getElementById('specModelType')?.textContent
                }))()""",
            )
            if (
                ready
                and "API Online" in (ready.get("status") or "")
                and ready.get("airlines", 0) >= 6
                and ready.get("kpiMae") not in (None, "", "—")
            ):
                break
            await asyncio.sleep(0.35)
        else:
            raise AssertionError(f"Dashboard failed initial load: {ready}")

        assert ready["specModel"] == "RandomForestRegressor"

        # Workflow A: Economy Prediction
        await _cdp_eval(ws, next_id(), "document.getElementById('presetEconomyBtn').click(); true;")
        await _cdp_eval(ws, next_id(), "document.getElementById('predictBtn').click(); true;")
        for _ in range(25):
            econ_res = await _cdp_eval(
                ws,
                next_id(),
                """(() => ({
                    hidden: document.getElementById('resultContent').classList.contains('hidden'),
                    price: document.getElementById('resPrice').textContent,
                    advHidden: document.getElementById('resAdvisoryBox').classList.contains('hidden')
                }))()""",
            )
            if not econ_res["hidden"] and "₹" in econ_res["price"]:
                break
            await asyncio.sleep(0.2)
        assert not econ_res["hidden"]
        assert "5,993.87" in econ_res["price"]
        assert econ_res["advHidden"] is True

        # Workflow B: Business Class (> 70k advisory)
        await _cdp_eval(ws, next_id(), "document.getElementById('presetBusinessBtn').click(); true;")
        await _cdp_eval(ws, next_id(), "document.getElementById('predictBtn').click(); true;")
        for _ in range(25):
            biz_res = await _cdp_eval(
                ws,
                next_id(),
                """(() => ({
                    price: document.getElementById('resPrice').textContent,
                    advHidden: document.getElementById('resAdvisoryBox').classList.contains('hidden'),
                    advTitle: document.getElementById('resAdvisoryTitle').textContent
                }))()""",
            )
            if "89,415.03" in biz_res["price"]:
                break
            await asyncio.sleep(0.2)
        assert "89,415.03" in biz_res["price"]
        assert biz_res["advHidden"] is False
        assert "70,000" in biz_res["advTitle"]

        # Invalid Input Validation Check (same source & destination)
        err_msg = await _cdp_eval(
            ws,
            next_id(),
            """(() => {
                const src = document.getElementById('sourceCity').value;
                document.getElementById('destinationCity').value = src;
                document.getElementById('predictBtn').click();
                return document.getElementById('err-destination_city').textContent;
            })()""",
        )
        assert "differ" in err_msg.lower()

        # Workflow C: Batch Prediction with Partial Failure
        await _cdp_eval(ws, next_id(), "document.getElementById('loadSampleBatchBtn').click(); true;")
        await _cdp_eval(ws, next_id(), "document.getElementById('runBatchBtn').click(); true;")
        for _ in range(25):
            batch_ui = await _cdp_eval(
                ws,
                next_id(),
                """(() => ({
                    summary: document.getElementById('batchSummaryBar').textContent,
                    rows: Array.from(document.querySelectorAll('#batchTableBody tr')).map(tr => tr.textContent)
                }))()""",
            )
            if "Succeeded: 3" in batch_ui["summary"]:
                break
            await asyncio.sleep(0.2)
        assert "Succeeded: 3 | Failed: 1" in batch_ui["summary"]
        assert len(batch_ui["rows"]) == 4

        # Workflow D: Analytics Charts Rendered via Chart.js (if CDN accessible)
        charts_info = await _cdp_eval(
            ws,
            next_id(),
            """(() => {
                const ids = ['chartBaselineVsTuned','chartMae','chartRmse','chartR2','chartFeatureImportance','chartCabinErrors','chartAirlineErrors','chartFareBrackets'];
                return {
                    hasChartLib: typeof window.Chart === 'function',
                    statuses: ids.map(id => {
                        const c = document.getElementById(id);
                        const rect = c.getBoundingClientRect();
                        return { id, w: rect.width, h: rect.height, hasInstance: typeof window.Chart === 'function' ? Boolean(window.Chart.getChart(c)) : false };
                    })
                };
            })()""",
        )
        if charts_info["hasChartLib"]:
            assert all(item["hasInstance"] and item["w"] > 0 and item["h"] > 0 for item in charts_info["statuses"])

        # Responsive Layout Checks (Desktop 1440x900, Tablet 768x1024, Mobile 390x844)
        for width, height in ((1440, 900), (768, 1024), (390, 844)):
            await ws.send(
                json.dumps(
                    {
                        "id": next_id(),
                        "method": "Emulation.setDeviceMetricsOverride",
                        "params": {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": width < 768},
                    }
                )
            )
            await asyncio.sleep(0.15)
            overflow = await _cdp_eval(
                ws,
                next_id(),
                "({ scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth })",
            )
            assert overflow["scrollW"] <= overflow["innerW"], f"Horizontal overflow at {width}x{height}: {overflow}"

        # Workflow E: Stop Backend -> Verify Connection Error -> Restart Backend -> Verify Recovery
        api_proc_holder[0].terminate()
        api_proc_holder[0].wait(timeout=5)

        await _cdp_eval(ws, next_id(), "document.getElementById('apiStatusPill').click(); true;")
        for _ in range(25):
            offline_state = await _cdp_eval(
                ws,
                next_id(),
                """(() => ({
                    status: document.getElementById('apiStatusText').textContent,
                    banner: document.getElementById('globalBanner').textContent,
                    bannerHidden: document.getElementById('globalBanner').classList.contains('hidden')
                }))()""",
            )
            if offline_state["status"] == "API Offline" and not offline_state["bannerHidden"]:
                break
            await asyncio.sleep(0.25)
        assert offline_state["status"] == "API Offline"
        assert not offline_state["bannerHidden"]

        api_proc_holder[0] = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port), "--log-level", "warning"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=api_env,
        )
        _wait_for_health(api_port, api_proc_holder[0])

        await _cdp_eval(ws, next_id(), "document.getElementById('apiStatusPill').click(); true;")
        for _ in range(25):
            recovered = await _cdp_eval(
                ws,
                next_id(),
                """(() => ({
                    status: document.getElementById('apiStatusText').textContent,
                    bannerHidden: document.getElementById('globalBanner').classList.contains('hidden')
                }))()""",
            )
            if "API Online" in recovered["status"] and recovered["bannerHidden"]:
                break
            await asyncio.sleep(0.3)
        assert "API Online" in recovered["status"]
        assert recovered["bannerHidden"] is True


@pytest.mark.skipif(
    not EDGE_EXE.exists() or os.getenv("RUN_BROWSER_E2E") != "1",
    reason="Real headless Edge browser E2E runs when RUN_BROWSER_E2E=1 outside sandbox.",
)
def test_real_browser_end_to_end_workflows() -> None:
    """Execute full Workflows A–E and responsive checks inside headless Microsoft Edge."""
    api_port = _free_port()
    fe_port = _free_port()
    cdp_port = _free_port()
    api_env = {
        **os.environ,
        "ALLOWED_ORIGINS": f"http://127.0.0.1:{fe_port},http://127.0.0.1:5500",
    }

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port), "--log-level", "warning"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=api_env,
    )
    fe_proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(fe_port), "--directory", "frontend", "--bind", "127.0.0.1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    api_holder = [api_proc]
    tmpdir = tempfile.mkdtemp(prefix="edge_e2e_")
    edge_proc = subprocess.Popen(
        [
            str(EDGE_EXE),
            "--headless=new",
            "--disable-gpu",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={tmpdir}",
            "about:blank",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        _wait_for_health(api_port, api_proc)

        cdp_ws_url = None
        for _ in range(40):
            try:
                targets = httpx.get(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0).json()
                page_targets = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if page_targets:
                    cdp_ws_url = page_targets[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.25)
        assert cdp_ws_url is not None, "Edge CDP debugging target did not become ready."

        asyncio.run(_run_real_edge_e2e(cdp_ws_url, api_port, fe_port, api_holder, api_env))
    finally:
        edge_proc.terminate()
        api_holder[0].terminate()
        fe_proc.terminate()
        for p in (edge_proc, api_holder[0], fe_proc):
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        shutil.rmtree(tmpdir, ignore_errors=True)
