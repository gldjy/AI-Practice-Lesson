#!/usr/bin/env python
"""
Serves the arm viewer and shares the current pose with arm_client.py.

Usage:
    python arm_server.py
    python arm_server.py --host 127.0.0.1 --port 8000 --no-browser

The page is available at http://127.0.0.1:8000/arm_model.html.
"""

import argparse
import json
import math
import os
import posixpath
import socket
import threading
import time
import uuid
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from arm_params import DEFAULT_POSE, format_pose, normalize_pose
from task_pick import TaskState

WORKS_DIR = Path(__file__).resolve().parent
API_PATH = "/api/pose"
PRESETS_PATH = "/api/presets"
TRANS_PATH = "/api/trans"
DETECTION_FRAME_PATH = "/api/detection/frame"
DETECTION_STREAM_PATH = "/api/detection/stream"
TASK_PATH = "/api/task"
PRESET_FILE = Path(
    os.environ.get("ARM_PRESETS_PATH") or (WORKS_DIR / ".data" / "presets.json")
)

BUILTIN_PRESETS = (
    {"id": "stand", "name": "初始姿态", "pose": dict(DEFAULT_POSE)},
    {
        "id": "bent",
        "name": "弯曲姿态",
        "pose": {1: 500, 2: 145, 3: 120, 4: 860, 5: 650, 6: 500},
    },
)

PRESET_NAME_LIMIT = 24


class PresetError(ValueError):
    """A preset request that should be reported to the page."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def preset_name(raw):
    """Validates a user-supplied action group name."""
    if not isinstance(raw, str):
        raise PresetError("动作组名称必须是字符串")
    name = raw.strip()
    if not name:
        raise PresetError("动作组名称不能为空")
    if len(name) > PRESET_NAME_LIMIT:
        raise PresetError(f"动作组名称不能超过 {PRESET_NAME_LIMIT} 个字符")
    return name


def preset_pose(raw):
    """Validates a full six-joint pose for a preset."""
    try:
        return normalize_pose(raw)
    except ValueError as exc:
        raise PresetError(str(exc)) from exc


class PresetStore:
    """Persists named poses under .data/presets.json."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.presets = []
        self.rev = 0
        self.updated = time.time()
        self._load()

    def _load(self):
        dirty = False
        items = []
        rev = 0
        updated = time.time()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                items = raw.get("presets", [])
                if isinstance(raw.get("rev"), int) and raw["rev"] >= 0:
                    rev = raw["rev"]
                if isinstance(raw.get("updated"), (int, float)):
                    updated = float(raw["updated"])
            elif isinstance(raw, list):
                items = raw
            if not isinstance(items, list):
                raise ValueError("presets 必须是列表")
        except FileNotFoundError:
            dirty = True
        except (OSError, ValueError) as exc:
            print(f"[Warning] 读取动作组失败: {exc}")
            self._backup()
            dirty = True

        builtin_ids = {builtin["id"] for builtin in BUILTIN_PRESETS}
        loaded = {}
        for item in items:
            try:
                preset_id = str(item["id"])
                name = preset_name(item["name"])
                pose = normalize_pose(item["pose"])
            except (KeyError, TypeError, ValueError):
                dirty = True
                continue
            if preset_id in builtin_ids:
                dirty = True
                continue
            loaded[preset_id] = {
                "id": preset_id,
                "name": name,
                "pose": pose,
                "builtin": False,
            }

        self.presets = [
            {
                "id": builtin["id"],
                "name": builtin["name"],
                "pose": dict(builtin["pose"]),
                "builtin": True,
            }
            for builtin in BUILTIN_PRESETS
        ] + list(loaded.values())
        self.rev = rev
        self.updated = updated

        if dirty:
            with self.lock:
                self._save()

    def _backup(self):
        try:
            self.path.replace(self.path.with_suffix(".json.bak"))
        except OSError:
            pass

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "rev": self.rev,
            "updated": self.updated,
            "presets": [
                {
                    "id": preset["id"],
                    "name": preset["name"],
                    "pose": preset["pose"],
                    "builtin": preset["builtin"],
                }
                for preset in self.presets
            ],
        }
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, self.path)

    def payload(self):
        with self.lock:
            return {
                "rev": self.rev,
                "updated": self.updated,
                "presets": [
                    {
                        "id": preset["id"],
                        "name": preset["name"],
                        "pose": dict(preset["pose"]),
                        "builtin": preset["builtin"],
                    }
                    for preset in self.presets
                ],
            }

    def snapshot(self):
        return self.payload()["presets"]

    def _touch(self):
        self.rev += 1
        self.updated = time.time()

    def _find(self, preset_id):
        for preset in self.presets:
            if preset["id"] == preset_id:
                return preset
        raise PresetError("动作组不存在", 404)

    def create(self, name, pose):
        name = preset_name(name)
        pose = preset_pose(pose)
        with self.lock:
            preset = {
                "id": uuid.uuid4().hex[:12],
                "name": name,
                "pose": pose,
                "builtin": False,
            }
            self.presets.append(preset)
            self._touch()
            self._save()
            return {
                "id": preset["id"],
                "name": preset["name"],
                "pose": dict(preset["pose"]),
                "builtin": False,
            }

    def update(self, preset_id, name=None, pose=None):
        with self.lock:
            preset = self._find(preset_id)
            if preset["builtin"]:
                raise PresetError("内置动作组不能修改", 403)
            if name is not None:
                preset["name"] = preset_name(name)
            if pose is not None:
                preset["pose"] = preset_pose(pose)
            self._touch()
            self._save()

    def delete(self, preset_id):
        with self.lock:
            preset = self._find(preset_id)
            if preset["builtin"]:
                raise PresetError("内置动作组不能删除", 403)
            self.presets.remove(preset)
            self._touch()
            self._save()


PRESETS = None
PRESET_INIT_LOCK = threading.Lock()


def get_presets():
    """Creates the shared store on first use, after any test patch."""
    global PRESETS
    if PRESETS is None:
        with PRESET_INIT_LOCK:
            if PRESETS is None:
                PRESETS = PresetStore(PRESET_FILE)
    return PRESETS


def normalized_path(raw):
    """Normalizes an HTTP path before applying the static allowlist."""
    return posixpath.normpath(unquote(urlparse(raw).path))


class PoseState:
    """Keeps the current pose safe to read from several HTTP threads."""

    def __init__(self, pose):
        self.pose = dict(pose)
        self.seq = 0
        self.updated = time.time()
        self.lock = threading.Lock()
        self.last_log = 0.0

    def snapshot(self):
        with self.lock:
            return dict(self.pose), self.seq, self.updated

    def update(self, pose):
        now = time.time()
        with self.lock:
            self.pose = dict(pose)
            self.seq += 1
            self.updated = now
            seq = self.seq
            should_log = now - self.last_log >= 1.0
            if should_log:
                self.last_log = now
        if should_log:
            print(f"[Pose {seq}] {format_pose(pose)}")

    def payload(self):
        pose, seq, updated = self.snapshot()
        return {"pose": pose, "seq": seq, "updated": updated}


class TransState:
    """Keeps the non-persistent conveyor target speed."""

    def __init__(self):
        self.speed = 0.0
        self.seq = 0
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            return {"speed": self.speed, "seq": self.seq}

    def update(self, speed):
        with self.lock:
            self.speed = speed
            self.seq += 1
            return {"speed": self.speed, "seq": self.seq}

    def stop(self):
        return self.update(0.0)


class DetectionFrameState:
    """Keeps only the newest annotated camera frame in memory."""

    def __init__(self):
        self.frame = None
        self.seq = 0
        self.condition = threading.Condition()

    def publish(self, frame):
        with self.condition:
            self.frame = frame
            self.seq += 1
            self.condition.notify_all()

    def wait_next(self, seq, timeout=1.0):
        with self.condition:
            if self.seq <= seq:
                self.condition.wait(timeout)
            if self.seq <= seq:
                return None, seq
            return self.frame, self.seq


STATE = PoseState(DEFAULT_POSE)
TRANS_STATE = TransState()
DETECTION_FRAMES = DetectionFrameState()
TASK_STATE = TaskState()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WORKS_DIR), **kwargs)

    def log_message(self, format, *args):
        # The client polls the pose endpoint, so the default access log
        # would flood the console.
        pass

    def list_directory(self, path):
        self.send_error(404)
        return None

    def end_headers(self):
        # Revalidate the viewer's inline JavaScript while keeping Three.js cached.
        if self.path == "/arm_model.html":
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_GET(self):
        path = normalized_path(self.path)
        if path == API_PATH:
            self.send_json(STATE.payload())
            return
        if path == TRANS_PATH:
            self.send_json(TRANS_STATE.snapshot())
            return
        if path == DETECTION_STREAM_PATH:
            self.stream_detection()
            return
        if path == TASK_PATH:
            self.send_json({**TASK_STATE.payload(), **TASK_STATE.detection_snapshot()})
            return
        if path == PRESETS_PATH:
            self.send_json(get_presets().payload())
            return
        if path in ("/", "/arm_model.html"):
            self.path = "/arm_model.html"
        elif path.startswith("/res/"):
            self.path = path
        else:
            self.send_error(404)
            return
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        path = normalized_path(self.path)
        if path == DETECTION_FRAME_PATH:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > 8 * 1024 * 1024:
                self.send_json({"error": "图像数据为空或超过 8 MiB"}, 400)
                return
            frame = self.rfile.read(length)
            if not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
                self.send_json({"error": "请求内容不是 JPEG 图像"}, 400)
                return
            DETECTION_FRAMES.publish(frame)
            try:
                detections = json.loads(self.headers.get("X-Detections", "[]"))
                frame_size = json.loads(self.headers.get("X-Frame-Size", "null"))
                if isinstance(detections, list):
                    TASK_STATE.publish_detections(detections, frame_size)
            except ValueError:
                pass
            self.send_json({"ok": True})
            return
        if path == TASK_PATH:
            try:
                payload = self.read_json(limit=1024)
                if "state" in payload:
                    state = payload["state"]
                    message = payload.get("message", "")
                    if state not in ("idle", "running", "stopping", "complete", "error"):
                        raise ValueError("无效的任务状态")
                    self.send_json(TASK_STATE.set_status(state, str(message)))
                    return
                if payload.get("ack"):
                    with TASK_STATE.lock:
                        TASK_STATE.request = "idle"
                        status = dict(TASK_STATE.status)
                    self.send_json(status)
                    return
                task = payload.get("task")
                command = payload.get("command")
                if task != "pick" or command not in ("start", "stop"):
                    raise ValueError("无效的分拣任务命令")
            except (AttributeError, ValueError, PresetError) as exc:
                self.send_json({"error": str(exc)}, 400)
                return
            TRANS_STATE.stop()
            self.send_json(TASK_STATE.remote_command(command))
            return
        if path == PRESETS_PATH:
            self.create_preset()
            return
        if path == TRANS_PATH:
            try:
                payload = self.read_json(limit=1024)
                speed = float(payload["speed"])
                if not math.isfinite(speed) or not -0.1 <= speed <= 0.1:
                    raise ValueError("传送带速度范围为 -0.1~0.1 m/s")
            except (KeyError, TypeError, ValueError, PresetError) as exc:
                self.send_json({"error": str(exc) or "无效的速度"}, 400)
                return
            self.send_json(TRANS_STATE.update(speed))
            return
        if path != API_PATH:
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 16 * 1024:
            self.send_json({"error": "请求体为空或过大"}, 400)
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if isinstance(payload, dict) and "pose" in payload:
                raw = payload["pose"]
            else:
                raw = payload
            pose = normalize_pose(raw)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
            return

        STATE.update(pose)
        self.send_json(STATE.payload())

    def do_PUT(self):
        path = normalized_path(self.path)
        preset_id = self.preset_id(path)
        if preset_id is None:
            self.send_error(404)
            return
        store = get_presets()
        try:
            payload = self.read_json()
            if not isinstance(payload, dict):
                raise PresetError("请求体必须是对象")
            if "name" not in payload and "pose" not in payload:
                raise PresetError("没有需要更新的字段")
            store.update(preset_id, payload.get("name"), payload.get("pose"))
        except PresetError as exc:
            self.send_json({"error": str(exc)}, exc.status)
            return
        self.send_json(store.payload())

    def do_DELETE(self):
        path = normalized_path(self.path)
        preset_id = self.preset_id(path)
        if preset_id is None:
            self.send_error(404)
            return
        store = get_presets()
        try:
            store.delete(preset_id)
        except PresetError as exc:
            self.send_json({"error": str(exc)}, exc.status)
            return
        self.send_json(store.payload())

    def create_preset(self):
        store = get_presets()
        try:
            payload = self.read_json()
            if not isinstance(payload, dict):
                raise PresetError("请求体必须是对象")
            store.create(payload.get("name"), payload.get("pose"))
        except PresetError as exc:
            self.send_json({"error": str(exc)}, exc.status)
            return
        self.send_json(store.payload())

    def read_json(self, limit=64 * 1024):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > limit:
            raise PresetError("请求体为空或过大")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise PresetError(f"无效的 JSON: {exc}") from exc

    @staticmethod
    def preset_id(path):
        prefix = PRESETS_PATH + "/"
        if not path.startswith(prefix):
            return None
        return path[len(prefix):] or None

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream_detection(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        seq = 0
        try:
            while True:
                frame, seq = DETECTION_FRAMES.wait_next(seq)
                if frame is None:
                    continue
                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                    + frame
                    + b"\r\n"
                )
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


class ArmServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def get_lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description="机械臂姿态网页与 HTTP 服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，局域网客户端用 0.0.0.0")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    TRANS_STATE.stop()

    if not (WORKS_DIR / "arm_model.html").exists():
        print("[Error] 找不到 arm_model.html")
        return 1

    try:
        server = ArmServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"[Error] 无法监听 {args.host}:{args.port}: {exc}")
        return 1

    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    local_url = f"http://{browser_host}:{args.port}/arm_model.html"
    print(f"[Info] 静态目录: {WORKS_DIR}")
    print(f"[Info] 初始姿态: {format_pose(DEFAULT_POSE)}")
    print(f"[Info] 网页: {local_url}")

    lan_ip = get_lan_ip()
    print(f"[Info] 客户端(本机): python arm_client.py --server {browser_host} --port {args.port}")
    if args.host in ("0.0.0.0", "") and lan_ip:
        print(f"[Info] 局域网: http://{lan_ip}:{args.port}/arm_model.html")
        print(f"[Info] 客户端(局域网): python arm_client.py --server {lan_ip} --port {args.port}")
    elif args.host in ("127.0.0.1", "localhost"):
        print("[Info] 仅本机可访问，需要局域网客户端时加 --host 0.0.0.0")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Info] 服务已停止")
    finally:
        TRANS_STATE.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
