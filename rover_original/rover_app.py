#!/usr/bin/env python3

from flask import Flask, Response, request
import io
import requests
from threading import Condition, Lock

from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
from libcamera import controls as libcontrols

import board
import busio
from adafruit_pca9685 import PCA9685

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ESP32_IP = "192.168.4.1"
ESP32_BASE_URL = f"http://{ESP32_IP}"

app = Flask(__name__)

# ---------------------------------------------------------------------------
# ARDUCAM CAMERA
# ---------------------------------------------------------------------------

class StreamingOutput(io.BufferedIOBase):

    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


picam2 = Picamera2()

picam2.configure(
    picam2.create_video_configuration(
        main={"size": (640, 480)}
    )
)

picam2.start()

picam2.set_controls({
    "AfMode": libcontrols.AfModeEnum.Continuous
})

cam_output = StreamingOutput()

picam2.start_recording(
    MJPEGEncoder(),
    FileOutput(cam_output)
)


def cam_frame_generator():

    while True:
        with cam_output.condition:
            cam_output.condition.wait()
            frame = cam_output.frame

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame + b'\r\n'
        )


@app.route('/cam_feed')
def cam_feed():

    return Response(
        cam_frame_generator(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ---------------------------------------------------------------------------
# GIMBAL CONTROL — PCA9685
# ---------------------------------------------------------------------------

gimbal_available = True

try:
    i2c = busio.I2C(board.SCL, board.SDA)
    pwm = PCA9685(i2c, address=0x40)
    pwm.frequency = 50

except (ValueError, OSError) as e:
    print(f"[warn] PCA9685 gimbal not available: {e}")
    gimbal_available = False


PAN_CHANNEL = 0
TILT_CHANNEL = 1

SERVOMIN = 110
SERVOMAX = 510
STEP = 5

gimbal_lock = Lock()

pan_angle = 90
tilt_angle = 90


def angle_to_duty(angle):

    angle = max(0, min(180, angle))

    pulse = int(
        SERVOMIN +
        (angle / 180.0) * (SERVOMAX - SERVOMIN)
    )

    return int(pulse / 4096 * 65535)


def set_servo_angle(channel, angle):

    if gimbal_available:
        pwm.channels[channel].duty_cycle = angle_to_duty(angle)


if gimbal_available:
    set_servo_angle(PAN_CHANNEL, pan_angle)
    set_servo_angle(TILT_CHANNEL, tilt_angle)


@app.route('/gimbal/move')
def gimbal_move():

    global pan_angle, tilt_angle

    direction = request.args.get('dir')

    with gimbal_lock:

        if direction == 'pan_left':
            pan_angle = max(0, pan_angle - STEP)

        elif direction == 'pan_right':
            pan_angle = min(180, pan_angle + STEP)

        elif direction == 'tilt_up':
            tilt_angle = min(180, tilt_angle + STEP)

        elif direction == 'tilt_down':
            tilt_angle = max(0, tilt_angle - STEP)

        elif direction == 'center':
            pan_angle, tilt_angle = 90, 90

        else:
            return "bad dir", 400

        set_servo_angle(PAN_CHANNEL, pan_angle)
        set_servo_angle(TILT_CHANNEL, tilt_angle)

    return f"pan={pan_angle} tilt={tilt_angle}"


# ---------------------------------------------------------------------------
# ROVER DRIVE CONTROL — ESP32
# ---------------------------------------------------------------------------

@app.route('/rover/start')
def rover_start():

    dir_key = request.args.get('dir')

    if dir_key not in ('w', 's', 'a', 'd', 'q', 'e'):
        return "bad dir", 400

    try:
        requests.get(
            f"{ESP32_BASE_URL}/start",
            params={"dir": dir_key},
            timeout=0.3
        )

    except requests.exceptions.RequestException as e:
        return f"esp32 unreachable: {e}", 502

    return "ok"


@app.route('/rover/stop')
def rover_stop():

    try:
        requests.get(
            f"{ESP32_BASE_URL}/stop",
            timeout=0.3
        )

    except requests.exceptions.RequestException as e:
        return f"esp32 unreachable: {e}", 502

    return "ok"


# ---------------------------------------------------------------------------
# FRONTEND — ROVER COMMAND CENTER
# IMPORTANT: ALL HTML/CSS/JS IS INSIDE THIS STRING
# ---------------------------------------------------------------------------

PAGE_HTML = r'''

<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>ROVER | Command Center</title>

<style>

/* ---------------- GLOBAL ---------------- */

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080d16;
    --panel: #101a29;
    --panel2: #142236;
    --border: #25384f;
    --cyan: #00d5ff;
    --blue: #087bff;
    --green: #20e5a0;
    --red: #ff5268;
    --text: #eaf5ff;
    --muted: #8196ac;
}

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: 'Inter', sans-serif;
    background: radial-gradient(
        circle at 50% 0%,
        #10253d 0%,
        #080d16 55%
    );
    color: var(--text);
    min-height: 100vh;
    overflow-x: hidden;
}

button {
    font-family: inherit;
    user-select: none;
    -webkit-user-select: none;
    -webkit-tap-highlight-color: transparent;
    cursor: pointer;
}

/* ---------------- HEADER ---------------- */

.topbar {
    min-height: 76px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 5%;
    border-bottom: 1px solid var(--border);
    background: rgba(8,13,22,.95);
    position: sticky;
    top: 0;
    z-index: 100;
    backdrop-filter: blur(15px);
}

.logo {
    display: flex;
    align-items: center;
    gap: 14px;
}

.logoIcon {
    width: 43px;
    height: 43px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    color: var(--cyan);
    font-size: 24px;
    background: #102a40;
    border: 1px solid #145477;
}

.logo h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: 20px;
    letter-spacing: 3px;
}

.logo p {
    font-size: 9px;
    letter-spacing: 3px;
    color: var(--muted);
    margin-top: 4px;
}

.headerRight {
    display: flex;
    align-items: center;
    gap: 20px;
}

.connection {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    color: var(--green);
    letter-spacing: 1px;
}

.dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 12px var(--green);
}

.systemTag {
    border: 1px solid var(--border);
    padding: 9px 13px;
    border-radius: 7px;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 1px;
}

/* ---------------- MAIN ---------------- */

.container {
    max-width: 1500px;
    padding: 30px 5%;
    margin: auto;
}

.pageHeading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 25px;
}

.pageHeading h2 {
    font-family: 'Orbitron', sans-serif;
    font-size: 19px;
    letter-spacing: 2px;
}

.pageHeading p {
    color: var(--muted);
    font-size: 11px;
    margin-top: 7px;
}

.liveTag {
    color: var(--red);
    border: 1px solid #74313c;
    background: #301922;
    padding: 8px 13px;
    border-radius: 6px;
    font-size: 10px;
    letter-spacing: 1px;
}

/* ---------------- LAYOUT ---------------- */

.mainGrid {
    display: grid;
    grid-template-columns: minmax(0, 1.7fr) minmax(300px, .8fr);
    gap: 22px;
    align-items: start;
}

.panel {
    background: linear-gradient(
        145deg,
        #122033,
        #0c1522
    );
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
}

.panelHeader {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 17px 20px;
    border-bottom: 1px solid var(--border);
}

.panelTitle {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
}

.panelSubtitle {
    font-size: 10px;
    color: var(--muted);
    margin-top: 5px;
}

/* ---------------- CAMERA ---------------- */

.cameraStatus {
    color: var(--green);
    font-size: 10px;
    letter-spacing: 1px;
}

.cameraArea {
    position: relative;
    background: #020509;
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 280px;
    aspect-ratio: 16 / 9;
}

.cameraArea img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    position: absolute;
    inset: 0;
}

.cameraOverlay {
    position: absolute;
    inset: 14px;
    pointer-events: none;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    z-index: 2;
}

.camLabel {
    font-family: 'Orbitron', sans-serif;
    font-size: 9px;
    color: var(--cyan);
    letter-spacing: 1px;
    background: rgba(0,0,0,.55);
    padding: 8px;
}

.crosshair {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%,-50%);
    color: rgba(0,213,255,.5);
    font-size: 35px;
    pointer-events: none;
}

.cameraFooter {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    padding: 13px 18px;
    font-size: 10px;
    color: var(--muted);
    border-top: 1px solid var(--border);
}

/* ---------------- CONTROL COLUMNS ---------------- */

.rightColumn {
    display: flex;
    flex-direction: column;
    gap: 20px;
}

.controlContent {
    padding: 20px;
}

/* ---------------- DRIVE BUTTONS ---------------- */

.driveGrid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    max-width: 340px;
    margin: auto;
}

.driveBtn {
    min-height: 76px;
    border-radius: 12px;
    border: 1px solid #28415b;
    background: linear-gradient(
        145deg,
        #1a2c42,
        #101c2b
    );
    color: var(--text);
    font-size: 22px;
    transition: .15s;
    touch-action: none;
}

.driveBtn span {
    display: block;
    font-size: 9px;
    color: var(--muted);
    margin-top: 6px;
    letter-spacing: 1px;
}

.driveBtn:hover {
    border-color: var(--cyan);
}

.driveBtn.held {
    background: #07577a;
    border-color: var(--cyan);
    box-shadow: 0 0 18px rgba(0,213,255,.22);
    transform: scale(.96);
}

.empty {
    visibility: hidden;
}

.stopBtn {
    display: block;
    width: 100%;
    max-width: 340px;
    margin: 16px auto 0;
    padding: 13px;
    border: 1px solid #71303c;
    background: #351b26;
    color: #ff788a;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 2px;
    border-radius: 9px;
}

.stopBtn:active {
    background: #662637;
}

.movementStatus {
    text-align: center;
    margin-top: 16px;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 1px;
}

.movementStatus strong {
    color: var(--cyan);
}

/* ---------------- GIMBAL ---------------- */

.gimbalContent {
    padding: 20px;
}

.gimbalGrid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 9px;
    max-width: 260px;
    margin: auto;
}

.gimbalBtn {
    min-height: 57px;
    border-radius: 10px;
    background: #172a3f;
    color: var(--cyan);
    border: 1px solid #29455e;
    font-size: 17px;
}

.gimbalBtn span {
    display: block;
    font-size: 8px;
    margin-top: 4px;
    color: var(--muted);
}

.gimbalBtn:active {
    background: #07577a;
}

.centerBtn {
    color: white;
    background: #07577a;
    border-color: var(--cyan);
    font-size: 10px;
    font-weight: 700;
}

.angleInfo {
    display: flex;
    justify-content: space-around;
    margin-top: 18px;
    padding: 13px;
    background: #0a1420;
    border-radius: 8px;
    border: 1px solid var(--border);
}

.angleInfo div {
    text-align: center;
}

.angleInfo small {
    display: block;
    color: var(--muted);
    font-size: 9px;
    margin-bottom: 6px;
}

.angleInfo strong {
    color: var(--cyan);
    font-family: 'Orbitron', sans-serif;
    font-size: 14px;
}

/* ---------------- INFORMATION ---------------- */

.bottomInfo {
    margin-top: 22px;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 15px;
}

.infoCard {
    padding: 17px;
    background: #101a29;
    border: 1px solid var(--border);
    border-radius: 10px;
}

.infoCard small {
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 1px;
}

.infoCard h3 {
    margin-top: 9px;
    font-size: 13px;
}

.infoCard p {
    margin-top: 5px;
    color: var(--muted);
    font-size: 10px;
}

.footer {
    text-align: center;
    padding: 28px 10px;
    font-size: 9px;
    color: #61758b;
    letter-spacing: 2px;
}

/* ---------------- RESPONSIVE ---------------- */

@media(max-width: 900px) {

    .mainGrid {
        grid-template-columns: 1fr;
    }

    .rightColumn {
        display: grid;
        grid-template-columns: 1fr 1fr;
        align-items: start;
    }

}

@media(max-width: 600px) {

    .topbar {
        padding: 12px 16px;
        min-height: 65px;
    }

    .logo h1 {
        font-size: 16px;
    }

    .logo p {
        font-size: 7px;
    }

    .systemTag {
        display: none;
    }

    .container {
        padding: 22px 13px;
    }

    .pageHeading h2 {
        font-size: 15px;
    }

    .mainGrid {
        gap: 15px;
    }

    .rightColumn {
        grid-template-columns: 1fr;
    }

    .cameraArea {
        min-height: 220px;
    }

    .driveBtn {
        min-height: 67px;
    }

    .bottomInfo {
        grid-template-columns: 1fr;
    }

}

</style>

</head>

<body>

<!-- HEADER -->

<header class="topbar">

    <div class="logo">

        <div class="logoIcon">⌘</div>

        <div>
            <h1>ROVER<span style="color:#00d5ff">.IO</span></h1>
            <p>ROBOTICS COMMAND CENTER</p>
        </div>

    </div>

    <div class="headerRight">

        <div class="connection">
            <span class="dot"></span>
            <span>LOCAL CONTROL</span>
        </div>

        <div class="systemTag">RASPBERRY PI</div>

    </div>

</header>


<!-- MAIN DASHBOARD -->

<main class="container">

    <div class="pageHeading">

        <div>
            <h2>MISSION CONTROL</h2>
            <p>ROVER REMOTE MONITORING & CONTROL SYSTEM</p>
        </div>

        <div class="liveTag">● LIVE FEED</div>

    </div>


    <div class="mainGrid">

        <!-- CAMERA PANEL -->

        <section class="panel">

            <div class="panelHeader">

                <div>
                    <div class="panelTitle">CAMERA MONITOR</div>
                    <div class="panelSubtitle">ARDUCAM LIVE STREAM</div>
                </div>

                <div class="cameraStatus">● STREAMING</div>

            </div>

            <div class="cameraArea">

                <img
                    src="/cam_feed"
                    alt="Rover Camera Feed"
                    id="cameraFeed"
                >

                <div class="cameraOverlay">

                    <div class="camLabel">CAM 01 / LIVE</div>
                    <div class="camLabel">640 × 480</div>

                </div>

                <div class="crosshair">+</div>

            </div>

            <div class="cameraFooter">

                <span>PRIMARY CAMERA</span>
                <span>RASPBERRY PI CAMERA</span>
                <span>MJPEG</span>

            </div>

        </section>


        <!-- RIGHT CONTROL COLUMN -->

        <div class="rightColumn">

            <!-- MOVEMENT CONTROL -->

            <section class="panel">

                <div class="panelHeader">

                    <div>
                        <div class="panelTitle">ROVER MOVEMENT</div>
                        <div class="panelSubtitle">MOTOR CONTROL SYSTEM</div>
                    </div>

                    <div style="color:#00d5ff;font-size:10px">
                        DRIVE
                    </div>

                </div>

                <div class="controlContent">

                    <div class="driveGrid">

                        <div class="empty"></div>

                        <button class="driveBtn" data-dir="w">
                            ↑
                            <span>FORWARD</span>
                        </button>

                        <div class="empty"></div>


                        <button class="driveBtn" data-dir="a">
                            ←
                            <span>LEFT</span>
                        </button>

                        <button class="driveBtn" data-dir="s">
                            ↓
                            <span>BACKWARD</span>
                        </button>

                        <button class="driveBtn" data-dir="d">
                            →
                            <span>RIGHT</span>
                        </button>


                        <button class="driveBtn" data-dir="q">
                            ↶
                            <span>PIVOT LEFT</span>
                        </button>

                        <div class="empty"></div>

                        <button class="driveBtn" data-dir="e">
                            ↷
                            <span>PIVOT RIGHT</span>
                        </button>

                    </div>

                    <button class="stopBtn" id="emergencyStop">
                        ■ &nbsp; STOP ROVER
                    </button>

                    <div class="movementStatus" id="status">
                        STATUS: <strong>READY</strong>
                    </div>

                </div>

            </section>


            <!-- GIMBAL CONTROL -->

            <section class="panel">

                <div class="panelHeader">

                    <div>
                        <div class="panelTitle">CAMERA GIMBAL</div>
                        <div class="panelSubtitle">PAN & TILT CONTROL</div>
                    </div>

                    <div style="color:#00d5ff;font-size:10px">
                        SERVO
                    </div>

                </div>

                <div class="gimbalContent">

                    <div class="gimbalGrid">

                        <div class="empty"></div>

                        <button class="gimbalBtn"
                        onclick="gimbalMove('tilt_up')">
                            ↑
                            <span>TILT UP</span>
                        </button>

                        <div class="empty"></div>


                        <button class="gimbalBtn"
                        onclick="gimbalMove('pan_left')">
                            ←
                            <span>PAN LEFT</span>
                        </button>

                        <button class="gimbalBtn centerBtn"
                        onclick="gimbalMove('center')">
                            CENTER
                        </button>

                        <button class="gimbalBtn"
                        onclick="gimbalMove('pan_right')">
                            →
                            <span>PAN RIGHT</span>
                        </button>


                        <div class="empty"></div>

                        <button class="gimbalBtn"
                        onclick="gimbalMove('tilt_down')">
                            ↓
                            <span>TILT DOWN</span>
                        </button>

                        <div class="empty"></div>

                    </div>


                    <div class="angleInfo">

                        <div>
                            <small>PAN</small>
                            <strong id="panValue">90°</strong>
                        </div>

                        <div>
                            <small>TILT</small>
                            <strong id="tiltValue">90°</strong>
                        </div>

                    </div>

                </div>

            </section>

        </div>

    </div>


    <!-- SYSTEM INFORMATION -->

    <div class="bottomInfo">

        <div class="infoCard">
            <small>CONTROL INTERFACE</small>
            <h3>WEB DASHBOARD</h3>
            <p>Browser-based remote rover operation</p>
        </div>

        <div class="infoCard">
            <small>PROCESSING UNIT</small>
            <h3>RASPBERRY PI</h3>
            <p>Camera streaming and gimbal management</p>
        </div>

        <div class="infoCard">
            <small>MOTOR CONTROLLER</small>
            <h3>ESP32</h3>
            <p>Wireless rover movement communication</p>
        </div>

    </div>

</main>


<footer class="footer">
    ROVER IOT SYSTEM | COMMAND CENTER
</footer>


<!-- JAVASCRIPT -->

<script>

let activeDir = null;
let keepAliveTimer = null;
let activeButton = null;

let panAngle = 90;
let tiltAngle = 90;


// ---------------- STATUS ----------------

function updateStatus(message, active = false) {

    const status = document.getElementById("status");

    status.innerHTML =
        'STATUS: <strong>' + message + '</strong>';

    status.style.color = active ? "#00d5ff" : "#8196ac";

}


// ---------------- GIMBAL ----------------

async function gimbalMove(dir) {

    try {

        const response = await fetch(
            "/gimbal/move?dir=" + dir
        );

        if (!response.ok) {
            throw new Error("Gimbal command failed");
        }

        if (dir === "pan_left") {
            panAngle = Math.max(0, panAngle - 5);
        }

        else if (dir === "pan_right") {
            panAngle = Math.min(180, panAngle + 5);
        }

        else if (dir === "tilt_up") {
            tiltAngle = Math.min(180, tiltAngle + 5);
        }

        else if (dir === "tilt_down") {
            tiltAngle = Math.max(0, tiltAngle - 5);
        }

        else if (dir === "center") {
            panAngle = 90;
            tiltAngle = 90;
        }

        document.getElementById("panValue").textContent =
            panAngle + "°";

        document.getElementById("tiltValue").textContent =
            tiltAngle + "°";

    }

    catch(error) {
        console.error("Gimbal error:", error);
    }

}


// ---------------- ROVER STOP ----------------

function stopDrive() {

    if (activeDir === null) return;

    clearInterval(keepAliveTimer);

    keepAliveTimer = null;

    activeDir = null;

    if (activeButton) {
        activeButton.classList.remove("held");
        activeButton = null;
    }

    updateStatus("STOPPED");

    fetch("/rover/stop")
        .catch(error => console.error(error));

}


// ---------------- ROVER START ----------------

function startDrive(dir, button = null) {

    if (activeDir === dir) return;

    stopDrive();

    activeDir = dir;
    activeButton = button;

    if (activeButton) {
        activeButton.classList.add("held");
    }

    updateStatus("MOVING " + dir.toUpperCase(), true);

    const sendCommand = () => {

        if (activeDir !== dir) return;

        fetch("/rover/start?dir=" + dir)
            .catch(error => console.error(error));

    };

    sendCommand();

    clearInterval(keepAliveTimer);

    keepAliveTimer = setInterval(
        sendCommand,
        300
    );

}


// ---------------- DRIVE BUTTONS ----------------

document.querySelectorAll(
    ".driveBtn[data-dir]"
).forEach(button => {

    const dir = button.dataset.dir;

    button.addEventListener("pointerdown", event => {

        event.preventDefault();

        if (activeDir === dir) return;

        try {
            button.setPointerCapture(event.pointerId);
        } catch(error) {
            console.warn(error);
        }

        startDrive(dir, button);

    });


    button.addEventListener("pointerup", event => {

        event.preventDefault();

        if (activeButton === button) {
            stopDrive();
        }

    });


    button.addEventListener("pointercancel", () => {

        if (activeButton === button) {
            stopDrive();
        }

    });


    button.addEventListener("lostpointercapture", () => {

        if (activeButton === button) {
            stopDrive();
        }

    });

});


// ---------------- EMERGENCY STOP ----------------

document.getElementById(
    "emergencyStop"
).addEventListener("click", stopDrive);


// ---------------- KEYBOARD CONTROL ----------------

document.addEventListener("keydown", event => {

    if (event.repeat) return;

    if (
        event.target.tagName === "INPUT" ||
        event.target.tagName === "TEXTAREA"
    ) return;

    const key = event.key.toLowerCase();

    if (["w", "a", "s", "d", "q", "e"].includes(key)) {
        startDrive(key);
    }

});


document.addEventListener("keyup", event => {

    const key = event.key.toLowerCase();

    if (key === activeDir) {
        stopDrive();
    }

});


// ---------------- SAFETY STOP ----------------

window.addEventListener("blur", stopDrive);

document.addEventListener("visibilitychange", () => {

    if (document.hidden) {
        stopDrive();
    }

});


// ---------------- CAMERA ERROR ----------------

document.getElementById(
    "cameraFeed"
).addEventListener("error", () => {

    console.error("Camera feed unavailable");

});

</script>

</body>
</html>

'''


# ---------------------------------------------------------------------------
# DASHBOARD ROUTE
# ---------------------------------------------------------------------------

@app.route('/')
def index():

    return PAGE_HTML


# ---------------------------------------------------------------------------
# START SERVER
# ---------------------------------------------------------------------------

if __name__ == '__main__':

    app.run(
        host='0.0.0.0',
        port=8000,
        threaded=True
    )
