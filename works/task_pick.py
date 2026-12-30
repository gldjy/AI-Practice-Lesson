#!/usr/bin/env python
"""Voice-driven color sorting task and its hard-coded taught poses."""

import json
import threading
import time
from urllib.request import Request, urlopen

from arm_motion import MotionFollower


OPEN = 550
CLOSED = 647
BELT_SPEED = 0.018
BELT_X = (0.37, 0.61)
BELT_Y = (0.30, 0.80)
BELT_2_Y = 0.30
BELT_3_Y = 0.55
BELT_4_Y = 0.80
TARGET_TOLERANCE_Y = 0.012
COARSE_ZONE_Y = 0.08
PULSE_MIN = 0.06
PULSE_MAX = 0.30
PULSE_SETTLE = 0.50
PULSE_GAIN = 0.50
NOMINAL_RATE_Y = 0.12
RATE_MIN = 0.03
RATE_MAX = 0.25
DETECTION_MAX_AGE = 2.5
VOICE_WINDOW = 1.8
VOICE_TIMEOUT = 25.0
STEP_DELAY = 0.2

COLOR_LABELS = {
    "黄色": "cube_yellow",
    "绿色": "cube_green",
    "蓝色": "cube_blue",
    "红色": "cube_red",
    "橙色": "cube_orange",
    "紫色": "cube_purple",
}
COLOR_ALIASES = {
    "黄色": ("cube_yellow", "yellow"),
    "绿色": ("cube_green", "green"),
    "蓝色": ("cube_blue", "blue"),
    "红色": ("cube_red", "red"),
    "橙色": ("cube_orange", "orange"),
    "紫色": ("cube_purple", "purple"),
}

POSE_OVERHEAD_CAMERA_3 = {1: OPEN, 2: 500, 3: 291, 4: 584, 5: 430, 6: 508}
POSE_BELT_3 = {1: OPEN, 2: 500, 3: 127, 4: 677, 5: 433, 6: 508}
POSE_F1 = {1: CLOSED, 2: 500, 3: 199, 4: 802, 5: 623, 6: 562}
POSE_F2 = {1: CLOSED, 2: 500, 3: 168, 4: 808, 5: 687, 6: 735}
POSE_RELEASE = {1: CLOSED, 2: 500, 3: 127, 4: 844, 5: 602, 6: 834}

WAYPOINTS = {
    "camera": POSE_OVERHEAD_CAMERA_3,
    "belt3": POSE_BELT_3,
    "f1": POSE_F1,
    "f2": POSE_F2,
    "release": POSE_RELEASE,
}


def match_color(text):
    """Returns the first color word found in the recognized text."""
    if not text:
        return None
    matches = [
        (text.find(color), color) for color in COLOR_LABELS if color in text
    ]
    if not matches:
        return None
    return min(matches)[1]


class TaskState:
    """Stores an in-memory task request and status for the web UI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.request = "idle"
        self.status = {"state": "idle", "message": "任务未启动", "seq": 0}
        self.detections = []
        self.frame_size = None
        self.detection_seq = 0
        self.detection_updated = 0.0

    def snapshot(self):
        with self.lock:
            return dict(self.status)

    def payload(self):
        with self.lock:
            return {**self.status, "command": self.request}

    def publish_detections(self, detections, frame_size=None):
        with self.lock:
            self.detections = detections
            self.frame_size = frame_size
            self.detection_seq += 1
            self.detection_updated = time.time()

    def detection_snapshot(self):
        with self.lock:
            # The browser and the server can have different wall clocks.
            age = max(0.0, time.time() - self.detection_updated)
            return {
                "detections": list(self.detections),
                "frame_size": self.frame_size,
                "detection_seq": self.detection_seq,
                "detection_updated": self.detection_updated,
                "detection_ttl": max(0.0, DETECTION_MAX_AGE - age),
            }

    def set_status(self, state, message):
        with self.lock:
            self.status = {
                "state": state,
                "message": message,
                "seq": self.status["seq"] + 1,
            }
            return dict(self.status)

    def remote_command(self, command):
        with self.lock:
            if command not in ("start", "stop"):
                raise ValueError("任务命令必须是 start 或 stop")
            if command == "start" and self.status["state"] in (
                "starting",
                "running",
                "stopping",
            ):
                return dict(self.status)
            if command == "stop" and self.status["state"] in (
                "idle",
                "complete",
                "error",
            ):
                return dict(self.status)
            self.request = command
            self.status = {
                "state": "starting" if command == "start" else "stopping",
                "message": "分拣任务正在启动" if command == "start" else "正在停止分拣任务",
                "seq": self.status["seq"] + 1,
            }
            return dict(self.status)


class RemoteTaskState:
    """Writes task progress to the arm server."""

    def __init__(self, base):
        self.base = base

    def set_status(self, state, message):
        request = Request(
            self.base + "/api/task",
            data=json.dumps({"state": state, "message": message}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=2.0) as response:
            return json.load(response)


class TaskRunner:
    """Executes one sorting cycle from voice command through closed-loop pickup."""

    def __init__(
        self,
        uart,
        state,
        pose_sender,
        detection_reader,
        initial_pose=None,
        voice=None,
        motion=None,
    ):
        self.uart = uart
        self.state = state
        self.pose_sender = pose_sender
        self.detection_reader = detection_reader
        self.voice = voice
        self.motion = motion if motion is not None else MotionFollower(initial_pose)
        self.phase = "idle"
        self.deadline = 0.0
        self.pose = dict(initial_pose) if initial_pose is not None else None
        self.stopping = False
        self.returning = False
        self.next_phase = None
        self.after_move_delay = 0.0
        self.current_speed = None
        self.last_status = None
        self.stop_requested = False
        self.detection_seq = 0
        self.detection_seen = 0.0
        self.target_color = None
        self.align_mode = "decide"
        self.align_deadline = 0.0
        self.align_wait_seq = 0
        self.align_gain = NOMINAL_RATE_Y
        self.align_pulse_duration = 0.0
        self.align_pulse_direction = 0
        self.align_pulse_start_y = 0.0
        self.motion_sent = False

    def _set_speed(self, speed):
        if speed != self.current_speed:
            self.uart.setTransSpeed(speed)
            self.current_speed = speed

    def _set_status(self, state, message):
        if (state, message) != self.last_status:
            self.state.set_status(state, message)
            self.last_status = (state, message)

    def _clear_gesture(self):
        sensors = getattr(self.uart, "sensors", None)
        ges = getattr(sensors, "ges", None)
        if ges is not None:
            ges.gesture = 0

    def start(self):
        if self.voice is None:
            raise RuntimeError("分拣任务缺少语音服务")
        self.stopping = False
        self.returning = False
        self.stop_requested = False
        self.target_color = None
        self.align_mode = "decide"
        self.align_deadline = 0.0
        self.align_wait_seq = 0
        self.align_gain = NOMINAL_RATE_Y
        self.align_pulse_duration = 0.0
        self.align_pulse_direction = 0
        self.align_pulse_start_y = 0.0
        self._clear_gesture()
        self._set_speed(0.0)
        self._set_status("running", "进入俯瞰摄像姿态")
        self._move("camera", wait_after=0.0)

    def stop(self):
        self.stopping = True
        self.stop_requested = True
        self._set_speed(0.0)
        if self.voice is not None:
            self.voice.cancel()
        self._set_status("stopping", "停止传送带并返回俯瞰摄像姿态")

    def _move(self, name, wait_after=0.0):
        target = dict(WAYPOINTS[name])
        if self.returning and self.pose is not None and self.pose.get(1) == OPEN:
            # Keep the gripper open while retracing F2 -> F1 -> camera.
            target[1] = OPEN
        self.motion.set_target(target)
        self.pose = target
        self.motion_sent = True
        if self.pose_sender is not None:
            self.pose_sender(target)
        self.phase = "move_wait"
        self.next_phase = name
        self.after_move_delay = wait_after
        state = "stopping" if self.stopping else "running"
        self._set_status(state, f"正在移动到 {name}")

    def _play(self, name, next_phase):
        self.voice.play(name)
        self.phase = "play_wait"
        self.next_phase = next_phase

    def tick(self):
        self.motion_sent = False
        if self.stop_requested:
            self.stop_requested = False
            if self.voice is not None:
                self.voice.cancel()
            self._move("camera", wait_after=0.0)
            return
        if self.phase == "move_wait":
            if self.motion.advance(time.monotonic(), self.uart):
                self.motion_sent = True
            if self.motion.is_busy():
                return
            if self.after_move_delay > 0:
                self.phase = "delay"
                self.deadline = time.monotonic() + self.after_move_delay
            else:
                self._after_waypoint()
            return
        if self.phase == "delay":
            if time.monotonic() < self.deadline:
                return
            self._after_waypoint()
            return
        if self.phase == "play_wait":
            if self.voice.is_playing():
                return
            self._after_audio()
            return
        if self.phase == "listen_wait":
            self._poll_listening()
            return
        if self.phase == "gesture_wait":
            self._poll_gesture()
            return
        if self.phase == "search":
            self._search_target()
            return
        if self.phase == "align":
            self._align_target()
            return
        if self.phase == "grip_wait":
            if time.monotonic() < self.deadline:
                return
            self.motion.set_gripper(CLOSED, self.uart)
            self.pose[1] = CLOSED
            if self.pose_sender is not None:
                self.pose_sender(self.pose)
            self._set_status(
                "running", f"夹爪已夹紧，{STEP_DELAY:g}秒后进入 F1 中转"
            )
            self.deadline = time.monotonic() + STEP_DELAY
            self.phase = "post_grip_delay"
            return
        if self.phase == "post_grip_delay":
            if time.monotonic() >= self.deadline:
                self._move("f1", wait_after=0.0)
            return
        if self.phase == "waypoint_delay":
            if time.monotonic() < self.deadline:
                return
            if self.next_phase == "f1":
                self._move("f2", wait_after=0.0)
            else:
                self._move("release", wait_after=0.0)
            return
        if self.phase == "release_wait":
            if time.monotonic() < self.deadline:
                return
            self.motion.set_gripper(OPEN, self.uart)
            self.pose[1] = OPEN
            if self.pose_sender is not None:
                self.pose_sender(self.pose)
            self._set_status("running", "夹爪已松开，播放 mission_accomplished")
            self._play("mission_accomplished", "return_f2")
            return

    def _after_waypoint(self):
        name = self.next_phase
        if name == "camera":
            if self.stopping:
                self._set_status("idle", "任务已停止，机械臂在俯瞰摄像姿态")
                self.phase = "idle"
            elif self.returning:
                color = self.target_color or "目标"
                self._set_status(
                    "complete", f"{color}方块已分拣，机械臂返回俯瞰摄像姿态"
                )
                self.phase = "idle"
            else:
                self._set_status("running", "播放 unit_ready，准备接收语音指令")
                self._play("unit_ready", "listen")
        elif name == "belt3":
            self.deadline = time.monotonic() + STEP_DELAY
            self.phase = "grip_wait"
            self._set_status(
                "running", f"到达传送带3姿态，{STEP_DELAY:g}秒后夹紧夹爪"
            )
        elif name == "f1":
            if self.returning:
                self._move("camera", wait_after=0.0)
            else:
                self.deadline = time.monotonic() + STEP_DELAY
                self.phase = "waypoint_delay"
                self._set_status(
                    "running", f"到达 F1 中转，{STEP_DELAY:g}秒后进入 F2 中转"
                )
        elif name == "f2":
            if self.returning:
                self._move("f1", wait_after=0.0)
            else:
                self.deadline = time.monotonic() + STEP_DELAY
                self.phase = "waypoint_delay"
                self._set_status(
                    "running", f"到达 F2 中转，{STEP_DELAY:g}秒后进入释放姿态"
                )
        elif name == "release":
            self.deadline = time.monotonic() + STEP_DELAY
            self.phase = "release_wait"
            self._set_status(
                "running", f"到达释放姿态，{STEP_DELAY:g}秒后松开夹爪"
            )

    def _after_audio(self):
        name = self.next_phase
        if name == "listen":
            self.phase = "listen_wait"
            self.deadline = time.monotonic() + VOICE_TIMEOUT
            self.voice.start_listening(VOICE_WINDOW)
            self._set_status("running", "正在接收语音指令")
        elif name == "search":
            self.phase = "search"
            self._set_status("running", f"搜索{self.target_color}方块")
            self._search_target()
        elif name == "gesture":
            self.phase = "gesture_wait"
            self._set_status("running", "语音未匹配，等待手势传感器信号")
        elif name == "belt3":
            self._move("belt3", wait_after=0.0)
        elif name == "return_f2":
            self.returning = True
            self._set_status("running", "释放方块，返回 F2 中转")
            self._move("f2", wait_after=0.0)

    def _poll_listening(self):
        result = self.voice.take_result()
        if result is None:
            if time.monotonic() < self.deadline:
                return
            self.voice.cancel()
            result = {"text": "", "error": "语音识别超时"}
        text = result.get("text") or ""
        error = result.get("error")
        color = match_color(text)
        if color:
            self.target_color = color
            self._set_status("running", f"识别到{color}，播放 new_product_options")
            self._play("new_product_options", "search")
            return
        if error:
            message = f"语音识别失败: {error}"
        else:
            message = f"语音未匹配: {text.strip() or '空文本'}"
        self._set_status("running", f"{message}，播放 on_hold")
        self._play("on_hold", "gesture")

    def _poll_gesture(self):
        sensors = getattr(self.uart, "sensors", None)
        ges = getattr(sensors, "ges", None)
        if ges is None or getattr(ges, "gesture", 0) <= 0:
            return
        ges.gesture = 0
        self._set_status("running", "检测到手势，播放 unit_ready")
        self._play("unit_ready", "listen")

    def _detection_fresh(self, detection):
        if detection is None:
            return False
        seq = detection.get("detection_seq", 0)
        if seq <= 0:
            return False
        now = time.monotonic()
        if seq != self.detection_seq:
            self.detection_seq = seq
            self.detection_seen = now
        return now - self.detection_seen <= DETECTION_MAX_AGE

    def _targets(self, detection):
        aliases = COLOR_ALIASES.get(self.target_color)
        if aliases is None:
            return []
        targets = []
        for item in (detection or {}).get("detections", []):
            if item.get("label") not in aliases:
                continue
            center = item.get("center")
            if not isinstance(center, (list, tuple)) or len(center) < 2:
                continue
            try:
                x, y = float(center[0]), float(center[1])
            except (TypeError, ValueError):
                continue
            if BELT_X[0] <= x <= BELT_X[1] and BELT_Y[0] <= y <= BELT_Y[1]:
                targets.append(item)
        return targets

    def _search_target(self):
        detection = self.detection_reader()
        if not self._detection_fresh(detection):
            self._set_speed(0.0)
            self._set_status("running", "等待首帧目标检测结果")
            return
        if not self._targets(detection):
            self._set_speed(-BELT_SPEED)
            self._set_status("running", f"传送带负向运行，搜索{self.target_color}方块")
            return
        self._set_speed(0.0)
        self.phase = "align"
        self.align_mode = "decide"
        self.align_pulse_duration = 0.0
        self.align_pulse_direction = 0
        self._set_status("running", f"闭环调整{self.target_color}方块到传送带3点位")
        self._align_target()

    def _begin_settle(self, now):
        self.align_mode = "settle"
        self.align_deadline = now + PULSE_SETTLE
        self.align_wait_seq = self.detection_seq

    def _align_target(self):
        detection = self.detection_reader()
        if not self._detection_fresh(detection):
            self._set_speed(0.0)
            self._set_status("running", "等待目标检测结果")
            return
        targets = self._targets(detection)
        if not targets:
            self._set_speed(0.0)
            self.phase = "search"
            self.align_mode = "decide"
            self.align_pulse_duration = 0.0
            self.align_pulse_direction = 0
            self._set_status("running", f"目标丢失，重新搜索{self.target_color}方块")
            return
        target = max(targets, key=lambda item: float(item.get("score", 0.0)))
        y = float(target["center"][1])
        now = time.monotonic()

        if self.align_mode == "coarse":
            delta = y - BELT_3_Y
            if abs(delta) > COARSE_ZONE_Y:
                self._set_speed(-BELT_SPEED if delta > 0 else BELT_SPEED)
                return
            self._set_speed(0.0)
            self.align_pulse_duration = 0.0
            self.align_pulse_direction = 0
            self._begin_settle(now)
            return
        if self.align_mode == "pulse":
            if now < self.align_deadline:
                return
            self._set_speed(0.0)
            self._begin_settle(now)
            return
        if self.align_mode == "settle":
            if now < self.align_deadline or self.detection_seq <= self.align_wait_seq:
                return
            if self.align_pulse_duration > 0 and self.align_pulse_direction != 0:
                moved = abs(y - self.align_pulse_start_y)
                rate = moved / max(self.align_pulse_duration, PULSE_MIN)
                rate = min(RATE_MAX, max(RATE_MIN, rate))
                self.align_gain = 0.5 * self.align_gain + 0.5 * rate
            self.align_pulse_duration = 0.0
            self.align_pulse_direction = 0
            self.align_mode = "decide"

        delta = y - BELT_3_Y
        if abs(delta) <= TARGET_TOLERANCE_Y:
            self._set_speed(0.0)
            self._set_status("running", "摆放完成，播放 product_received")
            self._play("product_received", "belt3")
            return
        direction = -1 if delta > 0 else 1
        if abs(delta) > COARSE_ZONE_Y:
            self.align_mode = "coarse"
            self._set_speed(direction * BELT_SPEED)
            self._set_status(
                "running", f"粗调{self.target_color}方块到传送带3点位"
            )
            return
        duration = abs(delta) / max(self.align_gain, RATE_MIN) * PULSE_GAIN
        duration = min(PULSE_MAX, max(PULSE_MIN, duration))
        self.align_mode = "pulse"
        self.align_deadline = now + duration
        self.align_pulse_duration = duration
        self.align_pulse_direction = direction
        self.align_pulse_start_y = y
        self._set_speed(direction * BELT_SPEED)
        self._set_status(
            "running", f"微调{self.target_color}方块到传送带3点位"
        )

    def close(self):
        if self.current_speed not in (None, 0.0):
            try:
                self.uart.setTransSpeed(0.0)
            except Exception:
                pass
            self.current_speed = 0.0
        if self.voice is not None:
            try:
                self.voice.close()
            except Exception:
                pass
