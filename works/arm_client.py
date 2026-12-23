#!/usr/bin/env python
"""
Mirrors the pose published by arm_server.py to the physical arm.

Run on the kit:
    python arm_client.py --serial /dev/ttyUSB0

Defaults for --server, --camera and --model-dir are read from works/.env
(see works/.env.example). Command-line flags override those values. Voice
playback and ASR read ASR_URL, ASR_API_KEY and AUDIO_INPUT_DEVICE from .env.

Test the network side without hardware:
    python arm_client.py --dry-run
"""

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from arm_params import VENDOR_STAND, format_pose, normalize_pose
from voice import VoiceService


ENV_FILE = Path(__file__).resolve().parent / ".env"


def load_env_file(path=None):
    """Loads KEY=VALUE pairs from a .env file without overriding environment."""
    if path is None:
        path = ENV_FILE
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def option_or_env(cli_value, env_name):
    """Returns the trimmed CLI value or falls back to the environment."""
    value = cli_value if cli_value is not None else os.environ.get(env_name, "")
    return value.strip()


class ServicePoller:
    """Polls task and conveyor endpoints without blocking the UART loop."""

    def __init__(self, base):
        self.base = base
        self.lock = threading.Lock()
        self.task = {}
        self.trans = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopped.set()

    def task_snapshot(self):
        with self.lock:
            return dict(self.task)

    def trans_snapshot(self):
        with self.lock:
            return self.trans

    def _run(self):
        while not self.stopped.is_set():
            try:
                task = fetch_task(self.base)
                with self.lock:
                    self.task = task
            except Exception:
                with self.lock:
                    self.task = {}
            try:
                trans = fetch_trans_speed(self.base)
                with self.lock:
                    self.trans = trans
            except Exception:
                with self.lock:
                    self.trans = None
            self.stopped.wait(0.2)


def normalize_base(server, port):
    """Turns a host or URL from --server into a http(s) base URL."""
    if "://" not in server:
        server = "http://" + server
    parsed = urlparse(server)
    if not parsed.hostname:
        raise ValueError(f"无效的服务器地址: {server}")
    scheme = parsed.scheme or "http"
    actual_port = parsed.port or port
    if actual_port is None:
        raise ValueError(
            f"服务器地址缺少端口，请使用 --port 或在地址中包含端口: {server}"
        )
    return f"{scheme}://{parsed.hostname}:{actual_port}"


FETCH_TIMEOUT = 5.0
SERVICE_TIMEOUT = 0.5
RETRY_DELAY = 0.2


def fetch_pose(base, timeout=FETCH_TIMEOUT):
    """Reads and validates the current pose from the server."""
    with urlopen(base + "/api/pose", timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        payload = json.load(response)
    raw = payload.get("pose") if isinstance(payload, dict) and "pose" in payload else payload
    return normalize_pose(raw)


def fetch_trans_speed(base, timeout=1.0):
    """Reads the current non-persistent conveyor speed command."""
    with urlopen(base + "/api/trans", timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        payload = json.load(response)
    speed = float(payload["speed"])
    seq = int(payload["seq"])
    if not math.isfinite(speed) or not -0.1 <= speed <= 0.1:
        raise ValueError(f"服务器传送带速度超出范围: {speed}")
    return speed, seq


def fetch_task(base, timeout=SERVICE_TIMEOUT):
    with urlopen(base + "/api/task", timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise ValueError("任务接口返回格式错误")
    return payload


def send_task_status(base, state, message):
    request = Request(
        base + "/api/task",
        data=json.dumps({"state": state, "message": message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=2.0) as response:
        return json.load(response)


def acknowledge_task(base):
    request = Request(
        base + "/api/task",
        data=b'{"ack":true}',
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=2.0):
        pass


def publish_pose(base, pose):
    request = Request(
        base + "/api/pose",
        data=json.dumps({"pose": pose}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=2.0):
        pass


def detection_loop(args, base, stopped):
    """Runs the shared preview detector and publishes annotated JPEG frames."""
    import cv2

    preview_path = Path(__file__).resolve().parents[1] / "tools" / "preview_detection.py"
    spec = importlib.util.spec_from_file_location("preview_detection", preview_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载检测模块: {preview_path}")
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)

    model_dir = preview.resolve_model_dir(args.model_dir)
    infer_cfg = preview.load_infer_config(model_dir)
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(infer_cfg.get("draw_threshold", 0.5))
    )
    predictor = preview.create_predictor(model_dir, args.device, args.threads)
    capture = preview.open_source(args.camera)
    if capture is None:
        raise ValueError("检测预览需要摄像头或视频流，不能使用单张图片")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"[Info] 检测预览已启动: {args.camera}, model={model_dir}", flush=True)
    frame_times = []
    try:
        while not stopped.is_set():
            ok, frame = capture.read()
            if not ok:
                if stopped.wait(0.05):
                    break
                continue
            started = time.perf_counter()
            detections = preview.detect(predictor, frame, infer_cfg, threshold)
            frame_times = (frame_times + [time.perf_counter() - started])[-30:]
            fps = 1.0 / preview.mean(frame_times) if frame_times else 0.0
            annotated = preview.draw(frame, detections, fps)
            encoded, jpeg = cv2.imencode(
                ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, args.preview_quality]
            )
            if not encoded:
                continue
            request = Request(
                base + "/api/detection/frame",
                data=jpeg.tobytes(),
                headers={
                    "Content-Type": "image/jpeg",
                    "X-Detections": json.dumps([
                        {
                            "label": item["label"],
                            "score": item["score"],
                            "box": item["box"],
                            "center": [
                                (item["box"][0] + item["box"][2]) / (2 * frame.shape[1]),
                                (item["box"][1] + item["box"][3]) / (2 * frame.shape[0]),
                            ],
                        }
                        for item in detections
                    ]),
                },
                method="POST",
            )
            try:
                with urlopen(request, timeout=2.0) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}")
            except Exception as exc:
                if not stopped.is_set():
                    print(f"[Warning] 上传检测预览失败: {exc}", flush=True)
                    stopped.wait(1.0)
    finally:
        capture.release()
        print("[Info] 检测预览已停止", flush=True)


def run_detection(args, base, stopped):
    try:
        detection_loop(args, base, stopped)
    except SystemExit as exc:
        print(f"[Error] 检测预览退出: {exc}", flush=True)
    except Exception as exc:
        print(f"[Error] 检测预览退出: {exc}", flush=True)


def wait_for_pose(base):
    """Blocks until the server answers with a valid pose."""
    while True:
        try:
            pose = fetch_pose(base)
        except Exception as exc:
            print(f"\r[Info] 等待服务器 {base} ({exc})", end="", flush=True)
            time.sleep(2.0)
            continue
        print(f"\r[Info] 已连接 {base}        ")
        return pose


def heartbeat(uart, stopped):
    """Sends the system heartbeat until the uart stops."""
    try:
        while uart.running and not stopped.is_set():
            uart.transmitSysHeart()
            stopped.wait(0.2)
    except Exception as exc:
        uart.io_error = exc


def check_uart(uart, require_connection=True):
    """Raises when the serial transport or controller communication fails."""
    if uart.io_error is not None:
        raise RuntimeError(f"串口收发失败: {uart.io_error}") from uart.io_error
    if not uart.running:
        raise RuntimeError("串口已停止")
    uart.comStatusCheck()
    if require_connection and not uart.connect:
        raise ConnectionError("下位机通信超时，停止发送机械臂动作")
    if uart.sensors.errorCode & (1 << 10):
        raise RuntimeError(f"下位机报告板间通信故障: 0x{uart.sensors.errorCode:04X}")


MAX_ROWS = 10  # setArmActions accepts ten rows.
MAX_STEP = 40  # Target step per row; the row cap can force a larger one.
SERVO_STEP = 15  # Keeps every single-servo command close to a checked pose.
SERVO_INTERVAL = 0.06  # Leaves the servos time to start moving between commands.
BUSY_DELAY = 0.05  # Re-check delay while an action group is still running.


def changed_joints(pose, previous):
    """Returns the joints whose target differs from the previous target."""
    return [
        joint
        for joint in sorted(pose)
        if previous is None or pose[joint] != previous.get(joint)
    ]


def build_rows(previous, pose):
    """Builds a multi-row action group that walks from previous to pose."""
    if previous is None:
        previous = pose
    deltas = {joint: pose[joint] - previous[joint] for joint in range(1, 7)}
    largest = max(abs(delta) for delta in deltas.values())
    steps = max(1, (largest + MAX_STEP - 1) // MAX_STEP)
    # Two rows are the minimum; the controller takes at most ten.
    count = min(MAX_ROWS, steps + 1)
    group = []
    for index in range(count):
        group.append(
            tuple(
                previous[joint] + round(deltas[joint] * index / (count - 1))
                for joint in range(1, 7)
            )
            + (0,)
        )
    return tuple(group)


def move_joint(uart, joint, start, end):
    """Walks one joint to its target with bounded single-servo commands."""
    delta = end - start
    steps = max(1, (abs(delta) + SERVO_STEP - 1) // SERVO_STEP)
    for index in range(1, steps + 1):
        uart.setArmAngle(joint, start + round(delta * index / steps))
        if index < steps:
            time.sleep(SERVO_INTERVAL)
    return steps


def apply_pose(uart, pose, previous=None):
    """Sends a changed pose while touching as few servos as possible."""
    changed = changed_joints(pose, previous)
    if not changed:
        return changed
    check_uart(uart)
    if len(changed) == 1:
        # Other servos keep their last target, so drift there cannot turn
        # into a jump when a single slider moves.
        joint = changed[0]
        steps = move_joint(uart, joint, previous[joint], pose[joint])
        print(
            f"[Apply] {format_pose(pose)}  changed={changed} servo={joint} steps={steps}",
            flush=True,
        )
        return changed
    # The controller slows down when it receives a stream of separate one-row
    # actions. A multi-row group keeps the motion continuous, and the extra
    # rows also carry the path between two targets.
    group = build_rows(previous, pose)
    uart.setArmActions(group)
    print(
        f"[Apply] {format_pose(pose)}  changed={changed} rows={len(group)} wait=0",
        flush=True,
    )
    return changed


def resync_pose(uart, pose):
    """Repeats every joint once so drift left by other tools is corrected."""
    check_uart(uart)
    joints = sorted(pose)
    for index, joint in enumerate(joints):
        uart.setArmAngle(joint, pose[joint])
        if index < len(joints) - 1:
            time.sleep(SERVO_INTERVAL)
    print(f"[Resync] {format_pose(pose)}", flush=True)


def vendor_stand_pose(uart):
    """Returns the final angles of the vendor stand action group."""
    frames = [frame for frame in uart.robotArm.actionStand if len(frame) > 6]
    return {joint: frames[-1][joint - 1] for joint in range(1, 7)}


def initialize_arm(uart):
    """Waits for controller traffic before enabling and sending vendor stand."""
    print("[Info] 等待下位机连接...", flush=True)
    uart.transmitSysHeart()
    deadline = time.monotonic() + 5.0
    while not uart.connect:
        check_uart(uart, require_connection=False)
        if time.monotonic() >= deadline:
            raise TimeoutError("5 秒内未收到下位机有效回包，未发送使能或 stand")
        time.sleep(0.05)
    print(
        f"[Info] 下位机已回包，错误码 0x{uart.sensors.errorCode:04X}", flush=True
    )
    time.sleep(1.0)  # Starts the boot delay after communication is established.
    check_uart(uart)
    uart.setEnable(True)
    time.sleep(0.3)  # Matches arm_test.py.
    check_uart(uart)
    print("[Info] 执行厂家 stand 初始化...", flush=True)
    uart.robotArmMoveit(uart.robotArm.Movement.stand)
    time.sleep(3.0)
    check_uart(uart)
    stand_pose = vendor_stand_pose(uart)
    print(f"[Info] 厂家 stand 已下发: {format_pose(stand_pose)}", flush=True)
    return stand_pose


STARTUP_DELTA = 100


def large_deltas(pose):
    """Returns joints that are far from the vendor stand pose."""
    return {
        joint: pose[joint] - VENDOR_STAND[joint]
        for joint in sorted(pose)
        if abs(pose[joint] - VENDOR_STAND[joint]) >= STARTUP_DELTA
    }


def run_dry(base, rate, last):
    """Prints pose changes without opening the serial port."""
    delay = 1.0 / rate
    while True:
        try:
            pose = fetch_pose(base)
        except Exception as exc:
            print(f"[Warning] 服务器不可用: {exc}")
            time.sleep(1.0)
            continue
        if pose != last:
            print(f"[Pose] {format_pose(pose)}")
            last = pose
        time.sleep(delay)


def run_arm(args, base, target_pose):
    """Applies server poses to the arm until interrupted."""
    try:
        from uart import Uart
    except ImportError as exc:
        print("[Error] 无法导入 uart（需要 pyserial），请先安装:", exc)
        return 1

    uart = Uart(args.serial)
    uart.trace = args.trace_serial
    try:
        uart.start()
    except Exception as exc:
        print(f"[Error] 无法打开串口 {args.serial}: {exc}")
        return 1

    stopped = threading.Event()
    heart_thread = threading.Thread(target=heartbeat, args=(uart, stopped), daemon=True)
    detection_stopped = threading.Event()
    detection_thread = None
    if getattr(args, "model_dir", None):
        detection_thread = threading.Thread(
            target=run_detection,
            args=(args, base, detection_stopped),
            daemon=True,
        )
    reset_on_exit = False
    control_started = False
    poller = None
    task_runner = None
    try:
        heart_thread.start()
        if detection_thread is not None:
            detection_thread.start()
        stand_pose = initialize_arm(uart)
        uart.setTransSpeed(0.0)

        print(f"[Info] 调整到 server 姿态: {format_pose(target_pose)}", flush=True)
        apply_pose(uart, target_pose, stand_pose)
        last = target_pose
        reset_on_exit = True
        control_started = True
        lost = False
        delay = 1.0 / args.rate
        last_change = time.monotonic()
        pending_resync = False
        print(f"[Info] 等待网页姿态更新: {base}/api/pose", flush=True)
        print(f"[Info] 等待网页传送带指令: {base}/api/trans", flush=True)
        trans_speed = 0.0
        trans_seq = None
        trans_lost = False
        task_command = None
        poller = ServicePoller(base)
        poller.start()

        while True:
            check_uart(uart)
            try:
                task_data = poller.task_snapshot()
                command = task_data.get("command")
                if command in ("start", "stop") and command != task_command:
                    acknowledge_task(base)
                    task_command = command
                    if command == "start" and task_runner is None:
                        if detection_thread is None:
                            send_task_status(base, "error", "启动分拣任务需要 --model-dir 检测模型")
                            task_command = None
                        else:
                            voice = None
                            try:
                                from task_pick import RemoteTaskState, TaskRunner

                                voice = VoiceService.from_env()
                                task_runner = TaskRunner(
                                    uart,
                                    RemoteTaskState(base),
                                    lambda pose: publish_pose(base, pose),
                                    poller.task_snapshot,
                                    initial_pose=last,
                                    voice=voice,
                                )
                                task_runner.start()
                            except Exception as exc:
                                task_command = None
                                if task_runner is not None:
                                    task_runner.close()
                                    task_runner = None
                                elif voice is not None:
                                    voice.close()
                                try:
                                    send_task_status(
                                        base, "error", f"启动分拣任务失败: {exc}"
                                    )
                                except Exception:
                                    pass
                    elif command == "stop" and task_runner is not None:
                        task_runner.stop()
                    elif command == "stop":
                        send_task_status(base, "idle", "任务已停止")
                if task_runner is not None:
                    task_runner.tick()
                    if task_runner.phase == "idle":
                        if task_runner.pose is not None:
                            last = dict(task_runner.pose)
                        task_runner.close()
                        task_runner = None
                        task_command = None
            except Exception as exc:
                print(f"[Warning] 分拣任务控制异常: {exc}", flush=True)
                if task_runner is not None:
                    try:
                        uart.setTransSpeed(0.0)
                        send_task_status(base, "error", str(exc))
                    except Exception:
                        pass
                    task_runner.close()
                    task_runner = None
                    task_command = None

            if task_runner is not None:
                time.sleep(BUSY_DELAY)
                continue

            desired = poller.trans_snapshot()
            if desired is None:
                if not trans_lost:
                    print("[Warning] 传送带控制服务器不可用，传送带已停止")
                    trans_lost = True
                if trans_speed != 0.0:
                    uart.setTransSpeed(0.0)
                    trans_speed = 0.0
            else:
                desired_speed, current_trans_seq = desired
                if trans_lost:
                    print("[Info] 传送带控制服务器已恢复")
                    trans_lost = False
                if current_trans_seq != trans_seq or desired_speed != trans_speed:
                    uart.setTransSpeed(desired_speed)
                    trans_speed = desired_speed
                    trans_seq = current_trans_seq
                    print(f"[Trans] {trans_speed:.3f} m/s", flush=True)
            if uart.getArmActionsBusy():
                # Wait for the running group; the server keeps the newest
                # pose, so polling again now would only waste requests.
                time.sleep(BUSY_DELAY)
                continue
            started = time.monotonic()
            try:
                pose = fetch_pose(base)
                if lost:
                    print("[Info] 服务器已恢复")
                    lost = False
            except Exception as exc:
                elapsed = time.monotonic() - started
                if not lost:
                    print(f"[Warning] 服务器不可用 ({elapsed:.1f}s): {exc}")
                    lost = True
                time.sleep(RETRY_DELAY)
                continue

            if pose != last:
                # Each group is paced by the serial writes inside
                # setArmActions, so the poll rate only sets the idle cadence.
                changed = apply_pose(uart, pose, last)
                last = pose
                last_change = time.monotonic()
                # A group already re-asserts every joint; only a single-servo
                # edit leaves the other joints untouched.
                pending_resync = len(changed) == 1
            elif (
                args.resync > 0
                and pending_resync
                and time.monotonic() - last_change >= args.resync
            ):
                resync_pose(uart, pose)
                last_change = time.monotonic()
                pending_resync = False
            time.sleep(delay)
    except Exception as exc:
        reset_on_exit = False
        print(f"[Error] 控制循环异常: {exc}")
        return 1
    finally:
        try:
            if reset_on_exit and uart.io_error is None and uart.connect:
                print("[Info] 复位机械臂并关闭串口...")
                uart.stop(0, 0)
            else:
                print("[Info] 初始化中断或通信异常，关闭串口。")
                if control_started and uart.running and uart.io_error is None:
                    uart.setTransSpeed(0.0)
        except Exception as exc:
            print(f"[Warning] 关闭串口时出错: {exc}")
        finally:
            stopped.set()
            detection_stopped.set()
            if poller is not None:
                poller.stop()
            if task_runner is not None:
                task_runner.close()
            uart.close()
            if heart_thread.ident is not None:
                heart_thread.join(timeout=1.5)
            if detection_thread is not None and detection_thread.ident is not None:
                detection_thread.join(timeout=3.0)


def main():
    load_env_file()
    parser = argparse.ArgumentParser(description="把 arm_server.py 的姿态同步到实体机械臂")
    parser.add_argument("--server", help="服务器主机或完整地址，默认读取 ARM_SERVER")
    parser.add_argument("--port", type=int, help="服务器未指定端口时使用")
    parser.add_argument("--serial", default="/dev/ttyUSB0", help="机械臂串口")
    parser.add_argument("--rate", type=float, default=10.0, help="轮询频率 Hz，默认 10")
    parser.add_argument(
        "--resync",
        type=float,
        default=3.0,
        help="姿态稳定多少秒后补发一次全关节指令，0 关闭",
    )
    parser.add_argument("--dry-run", action="store_true", help="不打开串口，只打印姿态")
    parser.add_argument("--yes", action="store_true", help="跳过启动确认")
    parser.add_argument("--trace-serial", action="store_true", help="打印实际发送的串口帧")
    parser.add_argument(
        "--model-dir", help="PaddleDetection 导出模型目录，默认读取 ARM_MODEL_DIR"
    )
    parser.add_argument("--camera", help="摄像头设备或视频流地址，默认读取 ARM_CAMERA")
    parser.add_argument("--device", default="CPU", choices=["CPU", "GPU"], help="检测设备")
    parser.add_argument("--threads", type=int, default=4, help="CPU 推理线程数")
    parser.add_argument("--threshold", type=float, default=None, help="检测置信度阈值")
    parser.add_argument("--preview-quality", type=int, default=80, help="预览 JPEG 质量 1~100")
    parser.add_argument("--force-start", action="store_true", help="允许从远离安全 stand 的姿态启动（危险）")
    args = parser.parse_args()

    args.server = option_or_env(args.server, "ARM_SERVER")
    args.camera = option_or_env(args.camera, "ARM_CAMERA")
    args.model_dir = option_or_env(args.model_dir, "ARM_MODEL_DIR")
    missing = [
        name
        for name, value in (
            ("--server / ARM_SERVER", args.server),
            ("--camera / ARM_CAMERA", args.camera),
            ("--model-dir / ARM_MODEL_DIR", args.model_dir),
        )
        if not value
    ]
    if missing:
        parser.error(
            "缺少客户端配置: "
            + ", ".join(missing)
            + "；请在 works/.env 中设置或通过命令行传入"
        )

    if args.rate <= 0:
        parser.error("--rate 必须大于 0")
    if args.resync < 0:
        parser.error("--resync 不能小于 0")
    if args.threads < 1:
        parser.error("--threads 必须大于 0")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold 必须在 0~1 之间")
    if not 1 <= args.preview_quality <= 100:
        parser.error("--preview-quality 必须在 1~100 之间")

    try:
        base = normalize_base(args.server, args.port)
    except ValueError as exc:
        print("[Error]", exc)
        return 1

    try:
        pose = wait_for_pose(base)
    except KeyboardInterrupt:
        print("\n[Info] 已取消")
        return 0
    print(f"[Info] 服务器姿态: {format_pose(pose)}")

    deltas = large_deltas(pose)
    if deltas:
        detail = ", ".join(
            f"{joint}号 {delta:+d} ({abs(delta) * 0.24:.0f}°)"
            for joint, delta in deltas.items()
        )
        print(f"[Warning] 目标姿态与厂家 stand 差异较大: {detail}")
        print("[Warning] client 会先执行厂家 stand，再直接应用这个姿态，中途可能撞到线缆或箱子。")

    if args.dry_run:
        print("[Info] dry-run，不打开串口")
        try:
            run_dry(base, args.rate, pose)
        except KeyboardInterrupt:
            print("\n[Info] 已停止")
        return 0

    if deltas and not args.force_start:
        print("[Error] 远姿态启动需要 --force-start，--yes 不会跳过保护。")
        print("[Error] 该姿态离厂家 stand 较远，确认夹具、线缆和周围空间后再加 --force-start。")
        return 1

    if not args.yes:
        if deltas:
            try:
                answer = input("仍然应用? [y/N] ").strip().lower()
            except EOFError:
                answer = "n"
            if answer != "y":
                print("[Info] 已取消")
                return 0
        else:
            print("[Warning] 机械臂会移动到上面的姿态，请确认周围安全。")
            try:
                answer = input("将这组角度应用到机械臂? [Y/n] ").strip().lower()
            except EOFError:
                answer = "n"
            if answer == "n":
                print("[Info] 已取消")
                return 0

    try:
        return run_arm(args, base, pose)
    except KeyboardInterrupt:
        print("\n[Info] 已停止")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
