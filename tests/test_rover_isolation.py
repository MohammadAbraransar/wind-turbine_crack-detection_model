"""Tests verifying preserved Rover endpoints and strict safety isolation from AI/NLP."""

from __future__ import annotations

from rover_pi.server import RoverConfig, create_rover_app


def test_rover_preserved_endpoints_and_safety_isolation(monkeypatch):
    monkeypatch.setenv("ROVER_ESP32_IP", "127.0.0.1")
    monkeypatch.delenv("ROVER_CONTROL_TOKEN", raising=False)
    cfg = RoverConfig()
    app = create_rover_app(cfg=cfg, hardware_enabled=False)
    client = app.test_client()

    # Original dashboard still served at /
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"ROVER.IO" in r_home.data

    # Health & status endpoints work even when camera/ESP32 are offline
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "degraded"

    r_status = client.get("/api/v1/rover/status")
    assert r_status.status_code == 200
    assert r_status.get_json()["esp32"]["reachable"] is False

    # Original gimbal routes still work identically (angle clamping & step=5)
    assert client.get("/gimbal/move?dir=pan_left").data == b"pan=85 tilt=90"
    assert client.get("/gimbal/move?dir=center").data == b"pan=90 tilt=90"
    assert client.get("/gimbal/move?dir=invalid").status_code == 400

    # Invalid rover dir rejected cleanly
    assert client.get("/rover/start?dir=z").status_code == 400
    # Unreachable ESP32 returns 502 cleanly without crashing rover server
    assert client.get("/rover/stop").status_code == 502
