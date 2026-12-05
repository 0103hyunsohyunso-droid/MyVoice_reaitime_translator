"""휴대폰 앱(app/mobile) 동시통역 모드 자동 시험: 진짜 크롬 + 가짜 마이크(내 한국어 녹음) + 진짜 Pod 서버.

하는 일
  1. 이 Mac 에서 앱 화면을 띄운다 (http://localhost:8765, 서버 주소는 --server 의 Pod)
  2. 크롬을 화면 없이 휴대폰 크기로 열고, 마이크 입력을 내 녹음 파일로 바꾼다
     (앞 1초 무음 + 한국어 문장 + 뒤 무음. 크롬 옵션 --use-file-for-fake-audio-capture)
  3. 로그인 확인(/api/auth/me)만 이 크롬 안에서 가짜 응답으로 채운다 → 서버에 시험 계정을 만들지 않음
     동시통역 연결(/ws/live) · Gemini · 목소리 변환은 진짜 서버를 쓴다
  4. 마이크 버튼을 누르고 기다린 뒤 말풍선 글자 · 재생된 소리 시각 · 화면 사진을 저장한다

실행:  .venv/bin/python scripts/e2e_app_sim.py --server https://<pod-id>-8000.proxy.runpod.net
결과:  out/e2e/app_sim_*.png + 화면에 요약
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from pipeline import audio, config
from pipeline import s2st_eval as S

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT_APP, PORT_CDP = 8765, 9333
LEAD_S = 1.0


def fake_mic_wav(src: Path, dst: Path, tail_s: float) -> tuple[float, float]:
    """크롬이 읽을 수 있는 48 kHz 16-bit wav (wave 모듈로 써야 함). → 녹음 안에서 말 시작·끝(초)"""
    sr = 48000
    y = audio.load(src, sr=sr)
    s0, s1 = S.speech_bounds(y, sr)
    y = np.concatenate([np.zeros(int(LEAD_S * sr)), y, np.zeros(int(tail_s * sr))])
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    return LEAD_S + s0, LEAD_S + s1


class CDP:
    """크롬 DevTools 프로토콜 최소 클라이언트."""

    def __init__(self, ws):
        self.ws, self.n, self.wait, self.handlers = ws, 0, {}, []

    async def run(self):
        async for raw in self.ws:
            m = json.loads(raw)
            if "id" in m and m["id"] in self.wait:
                self.wait.pop(m["id"]).set_result(m)
            elif "method" in m:
                for h in self.handlers:
                    asyncio.create_task(h(m))

    async def send(self, method, **params):
        self.n += 1
        fut = asyncio.get_running_loop().create_future()
        self.wait[self.n] = fut
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        r = await asyncio.wait_for(fut, 30)
        if "error" in r:
            raise RuntimeError(f"{method}: {r['error']}")
        return r.get("result", {})

    async def js(self, expr):
        r = await self.send("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True, userGesture=True)
        return r.get("result", {}).get("value")

    async def shot(self, path: Path):
        r = await self.send("Page.captureScreenshot", format="png")
        path.write_bytes(base64.b64decode(r["data"]))


async def main_async(a):
    import websockets
    out = config.ROOT / "out" / "e2e"
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="e2e_sim_"))
    wav = tmp / "mic.wav"
    sp0, sp1 = fake_mic_wav(config.ROOT / "eval_real" / f"{a.sentence}.wav", wav, a.wait_s)

    http = subprocess.Popen(["python3", "-m", "http.server", str(PORT_APP), "--bind", "127.0.0.1",
                             "--directory", str(config.ROOT / "app" / "mobile")],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen([
        CHROME, "--headless=new", f"--remote-debugging-port={PORT_CDP}", f"--user-data-dir={tmp / 'prof'}",
        "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        f"--use-file-for-fake-audio-capture={wav}", "--disable-features=AudioServiceSandbox",
        "--autoplay-policy=no-user-gesture-required", "--window-size=412,915", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT_CDP}/json/list", timeout=2))
                page = next(p for p in pages if p["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        async with websockets.connect(page["webSocketDebuggerUrl"], max_size=None) as ws:
            cdp = CDP(ws)
            reader = asyncio.create_task(cdp.run())
            logs = []
            fake_user = json.dumps({"user": {"name": "테스트", "profile": a.profile}}).encode()

            async def on_event(m):
                if m["method"] == "Fetch.requestPaused":
                    p = m["params"]
                    if p["request"]["method"] == "OPTIONS":
                        body, code = b"", 204
                    else:
                        body, code = fake_user, 200
                    await cdp.send("Fetch.fulfillRequest", requestId=p["requestId"], responseCode=code,
                                   responseHeaders=[{"name": "Content-Type", "value": "application/json"},
                                                    {"name": "Access-Control-Allow-Origin", "value": f"http://localhost:{PORT_APP}"},
                                                    {"name": "Access-Control-Allow-Headers", "value": "*"}],
                                   body=base64.b64encode(body).decode())
                elif m["method"] == "Runtime.consoleAPICalled":
                    logs.append(" ".join(str(x.get("value", x.get("description", ""))) for x in m["params"]["args"]))
                elif m["method"] == "Runtime.exceptionThrown":
                    logs.append("예외: " + m["params"]["exceptionDetails"].get("text", "") +
                                str(m["params"]["exceptionDetails"].get("exception", {}).get("description", "")))
            cdp.handlers.append(on_event)

            await cdp.send("Page.enable")
            await cdp.send("Runtime.enable")
            await cdp.send("Fetch.enable", patterns=[{"urlPattern": "*/api/auth/me*"}])
            await cdp.send("Emulation.setDeviceMetricsOverride", width=412, height=915, deviceScaleFactor=2, mobile=True)
            seed = json.dumps({"account": {"email": "e2e@local", "token": "e2e"}, "name": "테스트",
                               "profile": a.profile, "server": a.server, "mode": "sim", "sound": False})
            await cdp.send("Page.addScriptToEvaluateOnNewDocument", source=f"""
              (() => {{
                if (location.port !== "{PORT_APP}") return;
                if (!sessionStorage.getItem("e2e")) {{ localStorage.setItem("myvoice.app.v2", {json.dumps(seed)}); sessionStorage.setItem("e2e", "1"); }}
                window.__e2e = {{ t0: null, audio: [], sent: [] }};
                const wsSend = WebSocket.prototype.send;
                WebSocket.prototype.send = function (d) {{      // 앱이 서버로 보낸 마이크 소리 모으기
                  if (d instanceof ArrayBuffer) __e2e.sent.push(new Int16Array(d.slice(0)));
                  else if (ArrayBuffer.isView(d)) __e2e.sent.push(new Int16Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength)));
                  return wsSend.apply(this, arguments);
                }};
                const st = AudioBufferSourceNode.prototype.start;
                AudioBufferSourceNode.prototype.start = function (when) {{
                  const c = this.context;
                  __e2e.audio.push({{ at: performance.now() + Math.max(0, (when || 0) - c.currentTime) * 1000, dur: this.buffer ? this.buffer.duration : 0 }});
                  return st.apply(this, arguments);
                }};
                const gum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
                navigator.mediaDevices.getUserMedia = async (c) => {{ const s = await gum(c); __e2e.t0 = performance.now(); return s; }};
              }})();""")
            await cdp.send("Page.navigate", url=f"http://localhost:{PORT_APP}/")
            await asyncio.sleep(4)
            screen = await cdp.js("document.querySelector('.live') && document.querySelector('.live').isConnected ? 'live' : document.body.innerText.slice(0, 200)")
            print("열린 화면:", screen, "· 방식:", await cdp.js("document.querySelector('.mode-pill')?.textContent"), flush=True)
            await cdp.shot(out / "app_sim_0_ready.png")
            if screen != "live":
                raise SystemExit("번역기 화면이 아니에요: " + str(screen))

            await cdp.js("document.querySelector('.mic').click()")
            await asyncio.sleep(3)
            print("상태:", await cdp.js("document.querySelector('.dock-status .st').textContent"), flush=True)
            await asyncio.sleep(max(0.0, a.wait_s - 3))
            await cdp.shot(out / "app_sim_1_talking.png")
            r = await cdp.js("""({
              turns: [...document.querySelectorAll('.turn')].map(t => ({ko: t.querySelector('.me .ko')?.textContent, en: t.querySelector('.bot .en')?.textContent})),
              replay: [...document.querySelectorAll('.turn .say-btn')].map(b => !b.disabled),
              t0: __e2e.t0, audio: __e2e.audio, status: document.querySelector('.dock-status .st').textContent })""")
            sent_b64 = await cdp.js("""(() => {
              const n = __e2e.sent.reduce((a, c) => a + c.length, 0), all = new Int16Array(n);
              let o = 0; for (const c of __e2e.sent) { all.set(c, o); o += c.length; }
              const u8 = new Uint8Array(all.buffer); let s = "";
              for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
              return btoa(s); })()""")
            await cdp.js("document.querySelector('.mic').click()")       # 정지
            await asyncio.sleep(2)
            await cdp.js("window.scrollTo(0, 0)")
            await cdp.shot(out / "app_sim_2_stopped.png")
            reader.cancel()
    finally:
        chrome.terminate()
        http.terminate()

    print("말풍선:", json.dumps(r["turns"], ensure_ascii=False), flush=True)
    print(f"{a.wait_s:.0f}초 시점 상태: {r['status']} · 다시 듣기 버튼 켜짐: {r['replay']}", flush=True)
    au = [x for x in r["audio"] if x["dur"] > 0.05]
    if r["t0"] and au:
        first = (au[0]["at"] - r["t0"]) / 1000
        print(f"재생된 소리 조각 {len(au)}개 · 마이크 켠 뒤 첫 소리 {first:.2f}초"
              f" · 녹음에서 말 끝 {sp1:.2f}초 → 말 끝→첫 소리 약 {first - sp1:+.2f}초"
              " (크롬 가짜 마이크가 켜지는 순간과 재생 장치 지연 때문에 대략값)", flush=True)
    else:
        print("재생된 소리가 없어요", flush=True)
    if logs:
        print("콘솔:", *logs[-8:], sep="\n  ")
    if a.dump and sent_b64:
        pcm = base64.b64decode(sent_b64)
        with wave.open(a.dump, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
        y = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        print(f"앱이 보낸 마이크 소리 {len(y) / 16000:.2f}초 · 최댓값 {np.abs(y).max():.3f} → {a.dump}")
    print("사진:", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--profile", default="이현서_ft")
    ap.add_argument("--sentence", default="T1_000")
    ap.add_argument("--wait_s", type=float, default=14.0)
    ap.add_argument("--dump", help="앱이 서버로 보낸 마이크 소리(16 kHz)를 이 wav 로 저장 (내 목소리라 out/ 밖 임시 폴더 권장)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
