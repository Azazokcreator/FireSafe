from __future__ import annotations
import os, time, threading, sqlite3, re, io
from collections import deque
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Tuple

import cv2, numpy as np, tkinter as tk
from PIL import Image, ImageTk
os.environ["SSL_CERT_FILE"] = "/etc/ssl/certs/ca-certificates.crt"


import warnings
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")

# ====================== CONFIG ======================
STREAM_URL = "http://127.0.0.1:8081/stream.mjpg"

MODEL_PATH = "models/best_fire_mobilenet_model3_fp16.tflite"
IMG_SIZE    = (128, 128)
THRESHOLD   = 0.5
FIRE_CONFIRM_FRAMES = 3
ALERT_HOLDOFF_SEC   = 30

INFER_FPS = 7
GUI_FPS   = 18

# PCA9685
PCA_ADDR   = 0x40
PAN_CH, TILT_CH = 0, 1
SERVO_PULSE = (500, 2500)
SERVO_RANGE = 180
STEP_DEG    = 5

# Автоскан по Горизонтали
PAN_MIN, PAN_MAX = 20, 160
PAN_STEP        = 2
SCAN_PERIOD_S   = 0.08

# Датчики
ENABLE_DHT = True
DHT_GPIO   = 4
DHT_TYPE   = "DHT22"

ENABLE_MQ2        = False
MQ2_VIA_MCP3008   = False
MCP3008_CHANNEL   = 0

# Логирование
DB_PATH = Path(__file__).with_name("events.sqlite")
LOG_EVERY_S = 5

# Telegram
TELEGRAM_ENABLE    = True
BOT_TOKEN = "<YOUR_TELEGRAM_BOT_TOKEN>"
CHAT_ID = "<YOUR_CHAT_ID>"
# ====================================================

# ------------------ SQLite ------------------
def db_init():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS events(
            ts TEXT PRIMARY KEY,
            temp_c REAL,
            rh REAL,
            mq2_raw REAL,
            fire_score REAL,
            risk REAL,
            action TEXT
        )
        """)
        con.commit()

def db_insert(ts: datetime, temp_c, rh, mq2_raw, fire_score, risk, action=""):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT OR REPLACE INTO events(ts,temp_c,rh,mq2_raw,fire_score,risk,action) VALUES(?,?,?,?,?,?,?)",
            (ts.isoformat(timespec="seconds"), temp_c, rh, mq2_raw, fire_score, risk, action)
        )
        con.commit()

def db_select_since(hours: float):
    since = datetime.now() - timedelta(hours=hours)
    with sqlite3.connect(DB_PATH) as con:
        cur = con.cursor()
        cur.execute("""
            SELECT ts,temp_c,rh,mq2_raw,fire_score,risk,action
            FROM events
            WHERE ts >= ?
            ORDER BY ts ASC
        """, (since.isoformat(timespec="seconds"),))
        return cur.fetchall()

# ------------------ TFLite -------------------
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    raise SystemExit(
        "tflite_runtime не найден. Установи в venv:\n"
        "pip install --extra-index-url https://google-coral.github.io/py-repo/ tflite-runtime==2.14.0"
    )

if not Path(MODEL_PATH).is_file():
    raise SystemExit(f"Нет модели: {MODEL_PATH}")

interpreter = tflite.Interpreter(model_path=MODEL_PATH, num_threads=2)
interpreter.allocate_tensors()
IN_IDX  = interpreter.get_input_details()[0]['index']
OUT_IDX = interpreter.get_output_details()[0]['index']

def infer_bgr(bgr: np.ndarray) -> float:
    x = cv2.resize(bgr, IMG_SIZE).astype(np.float32) / 255.0
    x = np.expand_dims(x, 0)
    interpreter.set_tensor(IN_IDX, x)
    interpreter.invoke()
    y = interpreter.get_tensor(OUT_IDX)
    return float(y.ravel()[0])

# -------------- Камера (фон) ----------------
class CamGrabber:
    def __init__(self, url: str):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.q = deque(maxlen=1)
        self.run = False

    def start(self):
        if self.run: return
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            ok, bgr = self.cap.read()
            if ok:
                self.q.append(bgr)
            else:
                time.sleep(0.01)

    def get(self) -> Optional[np.ndarray]:
        return self.q[-1] if self.q else None

    def stop(self):
        self.run = False
        time.sleep(0.05)
        try: self.cap.release()
        except: pass

# -------------- Серво (PCA9685) -------------
from adafruit_servokit import ServoKit
i2c_lock = threading.Lock()
kit = ServoKit(channels=16, address=PCA_ADDR)
for ch in (PAN_CH, TILT_CH):
    s = kit.servo[ch]
    s.set_pulse_width_range(*SERVO_PULSE)
    s.actuation_range = SERVO_RANGE

horiz_angle = 90
vert_angle  = 0

def _write_servo(ch: int, angle: int):
    with i2c_lock:
        kit.servo[ch].angle = angle

# стартовые положения
_write_servo(PAN_CH,  horiz_angle)
_write_servo(TILT_CH, vert_angle)

def set_horiz(a: int):
    global horiz_angle
    a = int(max(0, min(SERVO_RANGE, a)))
    horiz_angle = a
    _write_servo(PAN_CH, a)

def set_vert(a: int):
    global vert_angle
    a = int(max(0, min(SERVO_RANGE, a)))
    vert_angle = a
    _write_servo(TILT_CH, a)

# -------------- Датчики (DHT/MQ2) ----------
_dht = None
if ENABLE_DHT:
    try:
        import board, adafruit_dht
        pin = getattr(board, f"D{DHT_GPIO}", None) or board.D4
        _dht = adafruit_dht.DHT22(pin, use_pulseio=False) if DHT_TYPE.upper()=="DHT22" else adafruit_dht.DHT11(pin, use_pulseio=False)
    except Exception:
        _dht = None
        ENABLE_DHT = False

_spi = None
if ENABLE_MQ2 and MQ2_VIA_MCP3008:
    try:
        import spidev
        _spi = spidev.SpiDev()
        _spi.open(0, 0)
        _spi.max_speed_hz = 1350000
    except Exception:
        _spi = None
        ENABLE_MQ2 = False

def _mcp3008_read(ch: int) -> Optional[int]:
    if _spi is None: return None
    if ch < 0 or ch > 7: return None
    r = _spi.xfer2([1, (8+ch)<<4, 0])
    val = ((r[1] & 3) << 8) | r[2]
    return val

class SensorWorker:
    def __init__(self, period_s: float = 2.2):
        self.period = period_s
        self.temp_c: Optional[float] = None
        self.rh: Optional[float] = None
        self.mq2_raw: Optional[float] = None
        self.lock = threading.Lock()
        self.run = False

    def start(self):
        if self.run: return
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            t, h, m = None, None, None
            if ENABLE_DHT and _dht is not None:
                try:
                    t = float(_dht.temperature)
                    h = float(_dht.humidity)
                except Exception:
                    pass
            if ENABLE_MQ2 and MQ2_VIA_MCP3008:
                raw = _mcp3008_read(MCP3008_CHANNEL)
                if raw is not None: m = float(raw)
            with self.lock:
                if t is not None: self.temp_c = t
                if h is not None: self.rh = h
                if m is not None: self.mq2_raw = m
            time.sleep(self.period)

    def read(self) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        with self.lock:
            return self.temp_c, self.rh, self.mq2_raw

    def stop(self):
        self.run = False

# -------------- Индекс риска ---------------
def compute_risk(fire_score: float, temp_c: Optional[float], rh: Optional[float], mq2_raw: Optional[float]):
    w_fire, w_t, w_rh, w_mq2 = 0.6, 0.15, 0.10, 0.15
    r_fire = np.clip(fire_score, 0, 1)

    if temp_c is None: r_t = 0.0
    else:
        r_t = (temp_c - 25.0) / (60.0 - 25.0)
        r_t = float(np.clip(r_t, 0, 1))

    if rh is None: r_rh = 0.0
    else:
        r_rh = (80.0 - rh) / (80.0 - 20.0)
        r_rh = float(np.clip(r_rh, 0, 1))

    if mq2_raw is None: r_mq2 = 0.0
    else:
        r_mq2 = float(np.clip(mq2_raw / 1023.0, 0, 1))

    risk = float(np.clip(w_fire*r_fire + w_t*r_t + w_rh*r_rh + w_mq2*r_mq2, 0, 1))

    if   risk >= 0.75: label, color = "HIGH",  (0,   0, 255)
    elif risk >= 0.50: label, color = "MED",   (0, 165, 255)
    elif risk >= 0.25: label, color = "LOW+",  (0, 255, 255)
    else:              label, color = "LOW",   (0, 255,   0)
    return risk, label, color

# -------------- Инференс (фон) -------------
class InferWorker:
    def __init__(self, cam: CamGrabber, sens: Optional[SensorWorker] = None):
        self.cam = cam
        self.sens = sens      # ссылка на датчики
        self.latest_score = 0.0
        self.fire_streak  = 0
        self.lock = threading.Lock()
        self.run = False
        self.last_log = 0.0

    def start(self):
        if self.run: return
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        interval = 1.0 / max(1, INFER_FPS)
        while self.run:
            t0 = time.time()
            bgr = self.cam.get()
            if bgr is None:
                time.sleep(0.01); continue

            try:
                score = infer_bgr(bgr)
            except Exception:
                score = 0.0

            with self.lock:
                self.latest_score = score
                self.fire_streak  = self.fire_streak + 1 if score >= THRESHOLD else 0

            # Логируем и датчики, и риск
            if time.time() - self.last_log >= LOG_EVERY_S:
                temp_c = rh = mq2_raw = None
                risk = None
                if self.sens is not None:
                    temp_c, rh, mq2_raw = self.sens.read()
                    risk, _, _ = compute_risk(score, temp_c, rh, mq2_raw)
                db_insert(datetime.now(), temp_c, rh, mq2_raw, score, risk, "")
                self.last_log = time.time()

            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    def get(self):
        with self.lock:
            return self.latest_score, self.fire_streak

    def stop(self):
        self.run = False

# -------------- Async Telegram -------------
import asyncio, aiohttp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def build_stats_png(hours: float) -> bytes:
    rows = db_select_since(hours)
    if not rows:
        fig, ax = plt.subplots(figsize=(8,3))
        ax.text(0.5, 0.5, "Нет данных", ha="center", va="center")
        ax.axis("off")
        buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
        return buf.getvalue()

    ts  = [datetime.fromisoformat(r[0]) for r in rows]
    t   = [r[1] if r[1] is not None else np.nan for r in rows]
    rh  = [r[2] if r[2] is not None else np.nan for r in rows]
    mq2 = [r[3] if r[3] is not None else np.nan for r in rows]
    fs  = [r[4] if r[4] is not None else np.nan for r in rows]
    rk  = [r[5] if r[5] is not None else np.nan for r in rows]

    fig, ax = plt.subplots(5,1, figsize=(9,8), sharex=True)
    ax[0].plot(ts, t);   ax[0].set_ylabel("T °C")
    ax[1].plot(ts, rh);  ax[1].set_ylabel("RH %")
    ax[2].plot(ts, mq2); ax[2].set_ylabel("MQ2")
    ax[3].plot(ts, fs);  ax[3].set_ylabel("fire"); ax[3].set_ylim(0,1); ax[3].axhline(THRESHOLD, linestyle="--")
    ax[4].plot(ts, rk);  ax[4].set_ylabel("risk"); ax[4].set_ylim(0,1)
    ax[-1].set_xlabel("time")
    fig.suptitle(f"FireSafe stats: last {hours:.0f}h")
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return buf.getvalue()

class AsyncTelegram:
    def __init__(self, bot_token: str, chat_id: int | str, total_timeout=20):
        self.base = f"https://api.telegram.org/bot{bot_token}"
        self.chat_id = str(chat_id)
        self.q: asyncio.Queue = asyncio.Queue(maxsize=200)
        self.loop = asyncio.new_event_loop()
        self.session: aiohttp.ClientSession | None = None
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.total_timeout = total_timeout
        self._stopping = threading.Event()
        self._offset = 0

        self.cmd_move_h: Optional[callable]  = None
        self.cmd_move_v: Optional[callable]  = None  # CHG: вертикаль отдельным коллбеком
        self.cmd_center: Optional[callable]  = None
        self.cmd_scan_on: Optional[callable] = None
        self.cmd_scan_off: Optional[callable]= None
        self.cmd_status: Optional[callable]  = None

    def set_handlers(self, *, move_h, move_v, center, scan_on, scan_off, status):
        self.cmd_move_h  = move_h
        self.cmd_move_v  = move_v
        self.cmd_center  = center
        self.cmd_scan_on = scan_on
        self.cmd_scan_off= scan_off
        self.cmd_status  = status

    def start(self):
        if not self.thread.is_alive():
            self.thread.start()

    def stop(self):
        self._stopping.set()
        try:
            self.loop.call_soon_threadsafe(
                lambda: self.q.put_nowait(("__stop__", {}))
            )
        except Exception:
            pass

    def send_text(self, text: str):
        self.loop.call_soon_threadsafe(self.q.put_nowait, ("text", {"text": text}))

    def send_photo_bgr(self, bgr: np.ndarray, caption: str = ""):
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        payload = {"jpg": jpg.tobytes(), "caption": caption}
        self.loop.call_soon_threadsafe(self.q.put_nowait, ("photo", payload))

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._main())
        except asyncio.CancelledError:
            pass
        finally:
            self.loop.close()

    async def _main(self):
        timeout = aiohttp.ClientTimeout(total=self.total_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            self.session = s
            send_task = asyncio.create_task(self._sender())
            poll_task = asyncio.create_task(self._poll_updates())
            await asyncio.gather(send_task, poll_task)

    async def _sender(self):
        while not self._stopping.is_set():
            try:
                kind, payload = await asyncio.wait_for(self.q.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            try:
                if kind == "__stop__":
                    continue
                if kind == "text":
                    await self._send_message(payload["text"])
                elif kind == "photo":
                    await self._send_photo(payload["jpg"], payload.get("caption", ""))
            except Exception:
                await asyncio.sleep(2.0)
            finally:
                self.q.task_done()

    async def _poll_updates(self):
        await self._send_message("FireSafe: /scan_on | /scan_off | /center | /left /right /up /down | /status | /stats [6h|12h|24h]")
        re_stats = re.compile(r"^/stats(?:\s+(\d+)\s*h)?$", re.IGNORECASE)
        while not self._stopping.is_set():
            try:
                params = {"timeout": 20, "offset": self._offset + 1}
                async with self.session.get(f"{self.base}/getUpdates", params=params) as r:
                    if r.status != 200:
                        await asyncio.sleep(2); continue
                    data = await r.json()
            except Exception:
                await asyncio.sleep(2); continue

            for upd in data.get("result", []):
                self._offset = upd.get("update_id", self._offset)
                msg = upd.get("message") or {}
                chat = msg.get("chat", {})
                if str(chat.get("id")) != self.chat_id:
                    continue
                text = (msg.get("text") or "").strip().lower()

                if text in ("/scan_on", "scan on"):
                    self.cmd_scan_on and self.cmd_scan_on()
                    await self._send_message("Автоскан: ВКЛ")
                elif text in ("/scan_off", "scan off"):
                    self.cmd_scan_off and self.cmd_scan_off()
                    await self._send_message("⏸ Автоскан: ВЫКЛ")
                elif text in ("/center", "center"):
                    self.cmd_center and self.cmd_center()
                    await self._send_message("Центр Гор=90 / Вер=0")
                elif text in ("/left", "left", "l"):
                    self.cmd_move_h and self.cmd_move_h(-STEP_DEG)
                elif text in ("/right", "right", "r"):
                    self.cmd_move_h and self.cmd_move_h(+STEP_DEG)
                elif text in ("/up", "up", "u"):
                    self.cmd_move_v and self.cmd_move_v(-STEP_DEG)
                elif text in ("/down", "down", "d"):
                    self.cmd_move_v and self.cmd_move_v(+STEP_DEG)
                elif text.startswith("/status"):
                    if self.cmd_status:
                        txt, img = self.cmd_status()
                        await self._send_message(txt)
                        if img is not None:
                            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                            if ok:
                                await self._send_photo(jpg.tobytes(), "Текущий кадр")
                else:
                    m = re_stats.match(text)
                    if m:
                        hours = float(m.group(1) or 6)
                        png = build_stats_png(hours)
                        await self._send_photo(png, f"Статистика за {hours:.0f} ч")

    async def _send_message(self, text: str, retries=3):
        data = {"chat_id": self.chat_id, "text": text, "parse_mode": "HTML"}
        for i in range(retries):
            try:
                async with self.session.post(f"{self.base}/sendMessage", data=data) as r:
                    if r.status == 200: return
            except Exception:
                pass
            await asyncio.sleep(1.0*(i+1))

    async def _send_photo(self, content: bytes, caption: str = "", retries=3):
        form = aiohttp.FormData()
        form.add_field("chat_id", self.chat_id)
        form.add_field("caption", caption)
        form.add_field("photo", content, filename="img.jpg",
                       content_type="image/jpeg" if content[:3]==b'\xff\xd8\xff' else "image/png")
        for i in range(retries):
            try:
                async with self.session.post(f"{self.base}/sendPhoto", data=form) as r:
                    if r.status == 200: return
            except Exception:
                pass
            await asyncio.sleep(1.0*(i+1))

# -------------- Автоскан -------------------
scan_enabled = True
def autoscan_loop(stop_ev: threading.Event):
    global horiz_angle, scan_enabled
    direction = +1
    while not stop_ev.is_set():
        if scan_enabled:
            nxt = horiz_angle + direction * PAN_STEP
            if nxt >= PAN_MAX:
                nxt, direction = PAN_MAX, -1
            elif nxt <= PAN_MIN:
                nxt, direction = PAN_MIN, +1
            set_horiz(nxt)
            time.sleep(SCAN_PERIOD_S)
        else:
            time.sleep(0.02)

# -------------- GUI ------------------------
class App:
    def __init__(self, root: tk.Tk, tg: Optional[AsyncTelegram]):
        self.root = root
        self.tg = tg
        self.root.title("FireSafe")
        self.root.protocol("WM_DELETE_WINDOW", self.on_quit)

        self.lbl = tk.Label(root, text="Загрузка...", font=("Arial", 11))
        self.lbl.pack(pady=2)

        self.canvas = tk.Label(root, bg="black")
        self.canvas.pack(padx=6, pady=4)

        pad = 4
        frm = tk.Frame(root); frm.pack(pady=2)
        tk.Button(frm, text="↑", width=7, command=lambda: self.on_btn_vert(-STEP_DEG)).grid(row=0, column=1, padx=pad, pady=pad)
        tk.Button(frm, text="←", width=7, command=lambda: self.on_btn_horiz(-STEP_DEG)).grid(row=1, column=0, padx=pad, pady=pad)
        tk.Button(frm, text="Центр", width=9, command=self.on_center).grid(row=1, column=1, padx=pad, pady=pad)
        tk.Button(frm, text="→", width=7, command=lambda: self.on_btn_horiz(+STEP_DEG)).grid(row=1, column=2, padx=pad, pady=pad)
        tk.Button(frm, text="↓", width=7, command=lambda: self.on_btn_vert(+STEP_DEG)).grid(row=2, column=1, padx=pad, pady=pad)

        self.lbl_servo = tk.Label(root, text="Horiz: 90°  |  Vert: 0°", font=("Arial", 10))
        self.lbl_servo.pack(pady=2)

        self.btn_scan = tk.Button(root, text="Автоскан ВКЛ", command=self.toggle_scan, width=18)
        self.btn_scan.pack(pady=2)

        self.btn_quit = tk.Button(root, text="Выход", command=self.on_quit, width=10)
        self.btn_quit.pack(pady=2)

        # Модули: сначала датчики, потом камера, потом инференс
        self.stop_ev = threading.Event()

        self.sens  = SensorWorker(period_s=2.2)
        self.sens.start()

        self.cam   = CamGrabber(STREAM_URL)
        self.cam.start()

        self.infer = InferWorker(self.cam, self.sens)
        self.infer.start()

        threading.Thread(target=autoscan_loop, args=(self.stop_ev,), daemon=True).start()

        root.bind("<Left>",  lambda e: self.on_btn_horiz(-STEP_DEG))
        root.bind("<Right>", lambda e: self.on_btn_horiz(+STEP_DEG))
        root.bind("<Up>",    lambda e: self.on_btn_vert(-STEP_DEG))
        root.bind("<Down>",  lambda e: self.on_btn_vert(+STEP_DEG))

        self.gui_interval_ms = int(1000 / max(1, GUI_FPS))
        self.last_alert = 0.0
        self.last_frame_bgr: Optional[np.ndarray] = None

        db_init()
        self.tg and self.tg.send_text("FireSafe запущен")

        if self.tg:
            self.tg.set_handlers(
                move_h=self._cmd_move_h,
                move_v=self._cmd_move_v,
                center=self._cmd_center,
                scan_on=self._cmd_scan_on,
                scan_off=self._cmd_scan_off,
                status=self._cmd_status
            )

        self.update_gui()

    # --- команды из TG ---
    def _cmd_move_h(self, delta: int):
        self.on_btn_horiz(delta)

    def _cmd_move_v(self, delta: int):
        self.on_btn_vert(delta)

    def _cmd_center(self):
        self.on_center()

    def _cmd_scan_on(self):
        global scan_enabled
        if not scan_enabled:
            scan_enabled = True
            self.btn_scan.config(text="Автоскан ВКЛ")

    def _cmd_scan_off(self):
        global scan_enabled
        if scan_enabled:
            scan_enabled = False
            self.btn_scan.config(text="⏸ Автоскан ВЫКЛ")

    def _cmd_status(self) -> Tuple[str, Optional[np.ndarray]]:
        score, _ = self.infer.get()
        t, h, mq2 = self.sens.read()
        risk, label, _ = compute_risk(score, t, h, mq2)
        parts = [
            "📡 Статус",
            f"• Horiz: {horiz_angle}°  |  Vert: {vert_angle}°",
            f"• fire_score: {score:.2f} (thr {THRESHOLD:.2f})",
            f"• T: {t:.1f}°C" if t is not None else "• T: n/a",
            f"• RH: {h:.0f}%" if h is not None else "• RH: n/a",
            f"• MQ2: {mq2:.0f}" if mq2 is not None else "• MQ2: n/a",
            f"• RISK: {label} ({risk:.2f})",
        ]
        txt = "\n".join(parts)
        frame = self.last_frame_bgr.copy() if self.last_frame_bgr is not None else None
        return txt, frame

    # --- кнопки GUI ---
    def on_btn_horiz(self, delta: int):
        global scan_enabled
        scan_enabled = False
        set_horiz(horiz_angle + delta)
        self.lbl_servo.config(text=f"Horiz: {horiz_angle}°  |  Vert: {vert_angle}°")

    def on_btn_vert(self, delta: int):
            global scan_enabled
        scan_enabled = False
        set_vert(vert_angle + delta)
        self.lbl_servo.config(text=f"Horiz: {horiz_angle}°  |  Vert: {vert_angle}°")

    def on_center(self):
        global scan_enabled
        scan_enabled = False
        set_horiz(90)
        set_vert(0)
        self.lbl_servo.config(text=f"Horiz: {horiz_angle}°  |  Vert: {vert_angle}°")

    def toggle_scan(self):
        global scan_enabled
        scan_enabled = not scan_enabled
        self.btn_scan.config(text=("Автоскан ВКЛ" if scan_enabled else "⏸ Автоскан ВЫКЛ"))

    # --- главный цикл GUI ---
    def update_gui(self):
        bgr = self.cam.get()
        if bgr is not None:
            self.last_frame_bgr = bgr

            score, streak = self.infer.get()
            temp_c, rh, mq2_raw = self.sens.read()
            risk, risk_label, risk_color = compute_risk(score, temp_c, rh, mq2_raw)

            vis = bgr.copy()
            cv2.putText(vis, f"{'FIRE' if score>=THRESHOLD else 'NO FIRE'} ({score:.2f})",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0,0,255) if score>=THRESHOLD else (0,255,0), 2)
            cv2.putText(vis, f"Horiz:{horiz_angle}  Vert:{vert_angle}",
                        (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            s2 = []
            if temp_c is not None: s2.append(f"T={temp_c:.1f}C")
            if rh is not None:     s2.append(f"RH={rh:.0f}%")
            if mq2_raw is not None:s2.append(f"MQ2={mq2_raw:.0f}")
            cv2.putText(vis, " | ".join(s2) if s2 else "Sensors: n/a", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

            cv2.putText(vis, f"RISK {risk_label} ({risk:.2f})",
                        (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.8, risk_color, 2)

            confirmed = (streak >= FIRE_CONFIRM_FRAMES)
            now = time.time()
            if confirmed and (now - self.last_alert > ALERT_HOLDOFF_SEC):
                self.last_alert = now
                if scan_enabled: self.toggle_scan()
                db_insert(datetime.now(), temp_c, rh, mq2_raw, score, risk, "ALERT")
                cap = (f"FIRE {score:.2f} | RISK {risk_label} ({risk:.2f}) "
                       f"{('T=%.1f°C ' % temp_c) if temp_c is not None else ''}"
                       f"{('RH=%.0f%% ' % rh) if rh is not None else ''}"
                       f"{('MQ2=%.0f' % mq2_raw) if mq2_raw is not None else ''}")
                self.tg and self.tg.send_photo_bgr(vis, cap)

            imtk = ImageTk.PhotoImage(Image.fromarray(vis[..., ::-1]))
            self.canvas.configure(image=imtk)
            self.canvas.image = imtk
            self.lbl.config(text=f"Поток OK | score={score:.2f}")
        else:
            self.lbl.config(text="Ожидание кадра...")

        self.root.after(int(1000/GUI_FPS), self.update_gui)

    def on_quit(self):
        try:
            self.stop_ev.set()
            self.infer.stop()
            self.sens.stop()
            self.cam.stop()
            with i2c_lock:
                kit.servo[PAN_CH].angle = None
                kit.servo[TILT_CH].angle = None
        except Exception:
            pass
        self.tg and self.tg.send_text("FireSafe остановлен")
        self.tg and self.tg.stop()
        self.root.destroy()

# -------------- main -----------------------
def main():
    tg = None
    if TELEGRAM_ENABLE and TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        tg = AsyncTelegram(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)
        tg.start()

    db_init()

    root = tk.Tk()
    app = App(root, tg)
    root.mainloop()

if __name__ == "__main__":
    main()
