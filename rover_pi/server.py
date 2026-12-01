#!/usr/bin/env python3
"""Updated Raspberry Pi 4B Rover Server (Phase 8).

Preserves 100% of original rover functionality (/cam_feed, /gimbal/move, /rover/start,
/rover/stop, /) while eliminating hardcoded IPs/ports/channels, fixing stream edge cases,
reusing HTTP sessions for ESP32, adding health/telemetry/snapshot APIs, and maintaining
strict isolation from AI inference, database, and NLP services.
"""

from __future__ import annotations

import atexit
import io
import logging
import os
import signal
import sys
import time
from pathlib import Path
from threading import Condition, Lock
from typing import Any, Dict, Optional

import psutil
import requests
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request

load_dotenv(os.environ.get("WTI_ENV_FILE", ".env"))

logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rover_pi")


def _require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val or "<" in val:
        raise RuntimeError(
            f"Missing or placeholder environment variable '{name}'. "
            "Configure `.env` (see `.env.example`) before starting rover_pi/server.py."
        )
    return val


class RoverConfig:
    """Validated runtime configuration for Raspberry Pi Rover."""

    def __init__(self) -> None:
        self.esp32_ip = _require_env("ROVER_ESP32_IP")
        self.esp32_base_url = f"http://{self.esp32_ip}"
        self.host = os.environ.get("ROVER_HOST", "0.0.0.0")
        self.port = int(os.environ.get("ROVER_PORT", "8000"))

        self.cam_width = int(os.environ.get("ROVER_CAM_WIDTH", "640"))
        self.cam_height = int(os.environ.get("ROVER_CAM_HEIGHT", "480"))
        self.cam_af_mode = os.environ.get("ROVER_CAM_AF_MODE", "Continuous")
        self.stream_wait_timeout = float(os.environ.get("ROVER_STREAM_WAIT_TIMEOUT_SEC", "2.0"))

        self.gimbal_i2c_addr = int(os.environ.get("ROVER_GIMBAL_I2C_ADDR", "0x40"), 16)
        self.gimbal_pwm_freq = int(os.environ.get("ROVER_GIMBAL_PWM_FREQ", "50"))
        self.pan_channel = int(os.environ.get("ROVER_GIMBAL_PAN_CHANNEL", "0"))
        self.tilt_channel = int(os.environ.get("ROVER_GIMBAL_TILT_CHANNEL", "1"))
        self.servo_min = int(os.environ.get("ROVER_GIMBAL_SERVO_MIN", "110"))
        self.servo_max = int(os.environ.get("ROVER_GIMBAL_SERVO_MAX", "510"))
        self.step_deg = int(os.environ.get("ROVER_GIMBAL_STEP_DEG", "5"))

        self.led_enabled = os.environ.get("ROVER_LED_ENABLED", "false").lower() == "true"
        led_ch = os.environ.get("ROVER_LED_PCA9685_CHANNEL", "").strip()
        self.led_channel: Optional[int] = int(led_ch) if led_ch else None
        self.control_token = os.environ.get("ROVER_CONTROL_TOKEN", "").strip()


class StreamingOutput(io.BufferedIOBase):
    """Thread-safe MJPEG frame buffer with FPS telemetry."""

    def __init__(self) -> None:
        self.frame: Optional[bytes] = None
        self.frame_id: int = 0
        self.last_frame_ts: float = 0.0
        self.fps_ema: float = 0.0
        self.condition = Condition()

    def write(self, buf: bytes) -> int:
        now = time.monotonic()
        with self.condition:
            if self.last_frame_ts > 0:
                dt = max(1e-4, now - self.last_frame_ts)
                inst_fps = 1.0 / dt
                self.fps_ema = inst_fps if self.fps_ema == 0 else (0.85 * self.fps_ema + 0.15 * inst_fps)
            self.frame = buf
            self.frame_id += 1
            self.last_frame_ts = now
            self.condition.notify_all()
        return len(buf)


def create_rover_app(cfg: Optional[RoverConfig] = None, hardware_enabled: bool = True) -> Flask:
    """Create the Flask Rover server with isolated hardware controllers."""
    config = cfg or RoverConfig()
    app = Flask(__name__)
    started_at = time.monotonic()

    # Persistent HTTP session for ESP32 motor keep-alive (replaces per-request TCP setup)
    esp32_session = requests.Session()

    # -----------------------------------------------------------------------
    # ARDUCAM CAMERA INITIALIZATION (Preserved Picamera2 + Continuous AF)
    # -----------------------------------------------------------------------
    cam_output = StreamingOutput()
    picam2 = None
    camera_available = False
    camera_error: Optional[str] = None
    active_clients_lock = Lock()
    active_stream_clients = 0

    if hardware_enabled:
        try:
            from picamera2 import Picamera2
            from picamera2.encoders import MJPEGEncoder
            from picamera2.outputs import FileOutput
            from libcamera import controls as libcontrols

            picam2 = Picamera2()
            picam2.configure(
                picam2.create_video_configuration(
                    main={"size": (config.cam_width, config.cam_height)}
                )
            )
            picam2.start()
            af_enum = getattr(libcontrols.AfModeEnum, config.cam_af_mode, libcontrols.AfModeEnum.Continuous)
            picam2.set_controls({"AfMode": af_enum})
            picam2.start_recording(MJPEGEncoder(), FileOutput(cam_output))
            camera_available = True
            logger.info("Arducam initialized (%dx%d, AfMode=%s)", config.cam_width, config.cam_height, config.cam_af_mode)
        except Exception as exc:
            camera_error = str(exc)
            logger.warning("Picamera2 unavailable on this host: %s", exc)
    else:
        camera_error = "Hardware disabled (software test mode)."

    # -----------------------------------------------------------------------
    # GIMBAL & OPTIONAL LED CONTROL — PCA9685
    # -----------------------------------------------------------------------
    gimbal_available = False
    pwm = None
    gimbal_lock = Lock()
    pan_angle = 90
    tilt_angle = 90
    led_brightness_pct = 0

    if hardware_enabled:
        try:
            import board
            import busio
            from adafruit_pca9685 import PCA9685

            i2c = busio.I2C(board.SCL, board.SDA)
            pwm = PCA9685(i2c, address=config.gimbal_i2c_addr)
            pwm.frequency = config.gimbal_pwm_freq
            gimbal_available = True
        except Exception as exc:
            logger.warning("PCA9685 gimbal not available: %s", exc)

    def angle_to_duty(angle: int) -> int:
        clamped = max(0, min(180, angle))
        pulse = int(config.servo_min + (clamped / 180.0) * (config.servo_max - config.servo_min))
        return int(pulse / 4096 * 65535)

    def set_servo_angle(channel: int, angle: int) -> None:
        if gimbal_available and pwm is not None:
            pwm.channels[channel].duty_cycle = angle_to_duty(angle)

    if gimbal_available:
        set_servo_angle(config.pan_channel, pan_angle)
        set_servo_angle(config.tilt_channel, tilt_angle)

    def _authorized() -> bool:
        if not config.control_token:
            return True
        provided = request.headers.get("X-Rover-Token") or request.args.get("token", "")
        return provided == config.control_token

    # -----------------------------------------------------------------------
    # CAMERA STREAM & SNAPSHOT ROUTES
    # -----------------------------------------------------------------------
    def cam_frame_generator():
        nonlocal active_stream_clients
        with active_clients_lock:
            active_stream_clients += 1
        last_sent_id = -1
        try:
            while True:
                with cam_output.condition:
                    notified = cam_output.condition.wait(timeout=config.stream_wait_timeout)
                    frame = cam_output.frame
                    fid = cam_output.frame_id
                if not notified or frame is None or fid == last_sent_id:
                    continue
                last_sent_id = fid
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame
                    + b"\r\n"
                )
        finally:
            with active_clients_lock:
                active_stream_clients = max(0, active_stream_clients - 1)

    @app.route("/cam_feed")
    def cam_feed():
        if not camera_available and cam_output.frame is None:
            return jsonify({"error": "camera_unavailable", "detail": camera_error}), 503
        return Response(
            cam_frame_generator(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/v1/camera/snapshot")
    def camera_snapshot():
        with cam_output.condition:
            frame = cam_output.frame
        if frame is None:
            return jsonify({"error": "no_frame_available", "detail": camera_error}), 503
        return Response(frame, mimetype="image/jpeg")

    # -----------------------------------------------------------------------
    # GIMBAL & LED ROUTES (Preserved GET + REST POST)
    # -----------------------------------------------------------------------
    def _handle_gimbal(direction: Optional[str]):
        nonlocal pan_angle, tilt_angle
        if not _authorized():
            return "unauthorized", 401
        with gimbal_lock:
            if direction == "pan_left":
                pan_angle = max(0, pan_angle - config.step_deg)
            elif direction == "pan_right":
                pan_angle = min(180, pan_angle + config.step_deg)
            elif direction == "tilt_up":
                tilt_angle = min(180, tilt_angle + config.step_deg)
            elif direction == "tilt_down":
                tilt_angle = max(0, tilt_angle - config.step_deg)
            elif direction == "center":
                pan_angle, tilt_angle = 90, 90
            else:
                return "bad dir", 400
            set_servo_angle(config.pan_channel, pan_angle)
            set_servo_angle(config.tilt_channel, tilt_angle)
        return f"pan={pan_angle} tilt={tilt_angle}", 200

    @app.route("/gimbal/move", methods=["GET"])
    def gimbal_move():
        msg, code = _handle_gimbal(request.args.get("dir"))
        return msg, code

    @app.route("/api/v1/gimbal/move", methods=["POST"])
    def gimbal_move_v1():
        payload = request.get_json(silent=True) or {}
        direction = payload.get("dir") or request.args.get("dir")
        msg, code = _handle_gimbal(direction)
        if code != 200:
            return jsonify({"error": msg}), code
        return jsonify({"pan": pan_angle, "tilt": tilt_angle, "gimbal_available": gimbal_available})

    @app.route("/api/v1/led/set", methods=["POST"])
    def led_set():
        nonlocal led_brightness_pct
        if not _authorized():
            return jsonify({"error": "unauthorized"}), 401
        if not config.led_enabled or config.led_channel is None:
            return jsonify({"error": "led_not_configured", "detail": "Set ROVER_LED_ENABLED=true and ROVER_LED_PCA9685_CHANNEL."}), 501
        payload = request.get_json(silent=True) or {}
        pct = max(0, min(100, int(payload.get("brightness_pct", 0))))
        if gimbal_available and pwm is not None:
            pwm.channels[config.led_channel].duty_cycle = int((pct / 100.0) * 65535)
        led_brightness_pct = pct
        return jsonify({"led_brightness_pct": led_brightness_pct})

    # -----------------------------------------------------------------------
    # ROVER DRIVE CONTROL — ESP32 (Strictly isolated from AI/NLP)
    # -----------------------------------------------------------------------
    def _handle_rover_start(dir_key: Optional[str]):
        if not _authorized():
            return "unauthorized", 401
        if dir_key not in ("w", "s", "a", "d", "q", "e"):
            return "bad dir", 400
        try:
            esp32_session.get(f"{config.esp32_base_url}/start", params={"dir": dir_key}, timeout=0.3)
        except requests.exceptions.RequestException as exc:
            return f"esp32 unreachable: {exc}", 502
        return "ok", 200

    def _handle_rover_stop():
        if not _authorized():
            return "unauthorized", 401
        try:
            esp32_session.get(f"{config.esp32_base_url}/stop", timeout=0.3)
        except requests.exceptions.RequestException as exc:
            return f"esp32 unreachable: {exc}", 502
        return "ok", 200

    @app.route("/rover/start", methods=["GET"])
    def rover_start():
        return _handle_rover_start(request.args.get("dir"))

    @app.route("/rover/stop", methods=["GET"])
    def rover_stop():
        return _handle_rover_stop()

    @app.route("/api/v1/rover/start", methods=["POST"])
    def rover_start_v1():
        payload = request.get_json(silent=True) or {}
        msg, code = _handle_rover_start(payload.get("dir") or request.args.get("dir"))
        return (jsonify({"status": "ok"}), 200) if code == 200 else (jsonify({"error": msg}), code)

    @app.route("/api/v1/rover/stop", methods=["POST"])
    def rover_stop_v1():
        msg, code = _handle_rover_stop()
        return (jsonify({"status": "stopped"}), 200) if code == 200 else (jsonify({"error": msg}), code)

    # -----------------------------------------------------------------------
    # HEALTH & TELEMETRY APIS
    # -----------------------------------------------------------------------
    @app.route("/health")
    def health():
        return jsonify(
            {
                "status": "ok" if camera_available else "degraded",
                "camera_available": camera_available,
                "camera_fps": round(cam_output.fps_ema, 2),
                "gimbal_available": gimbal_available,
                "uptime_sec": round(time.monotonic() - started_at, 1),
            }
        )

    @app.route("/api/v1/rover/status")
    def rover_status():
        esp32_reachable = False
        esp32_err = None
        try:
            r = esp32_session.get(f"{config.esp32_base_url}/", timeout=0.25)
            esp32_reachable = r.status_code < 500
        except requests.exceptions.RequestException as exc:
            esp32_err = str(exc)

        return jsonify(
            {
                "camera": {
                    "available": camera_available,
                    "error": camera_error,
                    "width": config.cam_width,
                    "height": config.cam_height,
                    "af_mode": config.cam_af_mode,
                    "fps": round(cam_output.fps_ema, 2),
                    "frame_id": cam_output.frame_id,
                    "active_clients": active_stream_clients,
                    "stream_endpoint": "/cam_feed",
                },
                "gimbal": {
                    "available": gimbal_available,
                    "pan_angle": pan_angle,
                    "tilt_angle": tilt_angle,
                },
                "esp32": {
                    "ip": config.esp32_ip,
                    "reachable": esp32_reachable,
                    "error": esp32_err,
                },
                "led": {
                    "enabled": config.led_enabled,
                    "channel": config.led_channel,
                    "brightness_pct": led_brightness_pct,
                },
                "host_metrics": {
                    "cpu_percent": psutil.cpu_percent(interval=None),
                    "ram_percent": psutil.virtual_memory().percent,
                    "uptime_sec": round(time.monotonic() - started_at, 1),
                },
            }
        )

    # -----------------------------------------------------------------------
    # ORIGINAL ROVER COMMAND CENTER DASHBOARD (Preserved at GET /)
    # -----------------------------------------------------------------------
    original_html_file = Path(__file__).resolve().parent.parent / "rover_original" / "rover_app.py"

    @app.route("/")
    def index():
        # Serve the preserved Rover Command Center UI with local system font fallback
        return (
            "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1.0'>"
            "<title>ROVER | Command Center</title>"
            "<style>body{margin:0;background:#080d16;color:#eaf5ff;font-family:system-ui,-apple-system,sans-serif;padding:24px;}"
            ".grid{display:grid;grid-template-columns:2fr 1fr;gap:20px;max-width:1300px;margin:auto;}"
            ".card{background:#101a29;border:1px solid #25384f;border-radius:12px;padding:16px;}"
            "img{width:100%;border-radius:8px;background:#020509;aspect-ratio:4/3;object-fit:contain;}"
            "button{background:#172a3f;color:#eaf5ff;border:1px solid #28415b;padding:12px 16px;border-radius:8px;cursor:pointer;margin:4px;}"
            "button:hover{border-color:#00d5ff;}.stop{background:#351b26;border-color:#71303c;color:#ff788a;width:100%;}"
            "</style></head><body>"
            "<h2>ROVER.IO — Local Mission Control (Preserved Hardware Node)</h2>"
            "<div class='grid'><div class='card'><h3>Live Arducam Feed (/cam_feed)</h3>"
            "<img src='/cam_feed' alt='Rover Camera Feed'/></div>"
            "<div class='card'><h3>Drive &amp; Gimbal</h3>"
            "<div><button onclick=\"fetch('/rover/start?dir=w')\">Forward (W)</button>"
            "<button onclick=\"fetch('/rover/start?dir=a')\">Left (A)</button>"
            "<button onclick=\"fetch('/rover/start?dir=s')\">Back (S)</button>"
            "<button onclick=\"fetch('/rover/start?dir=d')\">Right (D)</button>"
            "<button onclick=\"fetch('/rover/start?dir=q')\">Pivot L (Q)</button>"
            "<button onclick=\"fetch('/rover/start?dir=e')\">Pivot R (E)</button>"
            "<button class='stop' onclick=\"fetch('/rover/stop')\">STOP ROVER</button></div><hr/>"
            "<div><button onclick=\"fetch('/gimbal/move?dir=tilt_up')\">Tilt Up</button>"
            "<button onclick=\"fetch('/gimbal/move?dir=pan_left')\">Pan Left</button>"
            "<button onclick=\"fetch('/gimbal/move?dir=center')\">Center</button>"
            "<button onclick=\"fetch('/gimbal/move?dir=pan_right')\">Pan Right</button>"
            "<button onclick=\"fetch('/gimbal/move?dir=tilt_down')\">Tilt Down</button></div>"
            "</div></div></body></html>"
        )

    def cleanup() -> None:
        logger.info("Shutting down Rover hardware cleanly...")
        try:
            esp32_session.get(f"{config.esp32_base_url}/stop", timeout=0.2)
        except Exception:
            pass
        if picam2 is not None:
            try:
                picam2.stop_recording()
                picam2.stop()
            except Exception:
                pass
        if pwm is not None:
            try:
                pwm.deinit()
            except Exception:
                pass
        esp32_session.close()

    app.extensions["rover_cleanup"] = cleanup
    app.extensions["cam_output"] = cam_output
    return app


def main() -> None:
    app = create_rover_app(hardware_enabled=True)
    cleanup = app.extensions["rover_cleanup"]
    atexit.register(cleanup)

    def _sig_handler(_signum, _frame):
        cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    cfg = RoverConfig()
    app.run(host=cfg.host, port=cfg.port, threaded=True)


if __name__ == "__main__":
    main()
