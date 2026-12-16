#!/usr/bin/env python
"""Closed-loop yellow-cube sorting task and its hard-coded taught poses."""

import threading
import time
import json
from urllib.request import Request, urlopen


OPEN = 550
CLOSED = 647
BELT_SPEED = 0.016
BELT_X = (0.37, 0.61)
BELT_Y = (0.30, 0.80)
BELT_2_Y = 0.30
BELT_3_Y = 0.55
BELT_4_Y = 0.80
TARGET_TOLERANCE_Y = 0.025

POSE_INITIAL_2 = {1: 575, 2: 500, 3: 500, 4: 508, 5: 508, 6: 490}
POSE_OVERHEAD_CAMERA_3 = {1: OPEN, 2: 500, 3: 291, 4: 584, 5: 430, 6: 508}
POSE_BELT_3 = {1: OPEN, 2: 500, 3: 127, 4: 677, 5: 433, 6: 508}
POSE_F1 = {1: CLOSED, 2: 500, 3: 199, 4: 802, 5: 623, 6: 562}
POSE_F2 = {1: CLOSED, 2: 500, 3: 168, 4: 808, 5: 687, 6: 735}
POSE_RELEASE = {1: CLOSED, 2: 500, 3: 127, 4: 844, 5: 602, 6: 834}

WAYPOINTS = {
    "initial": POSE_INITIAL_2,
    "camera": POSE_OVERHEAD_CAMERA_3,
    "belt3": POSE_BELT_3,
    "f1": POSE_F1,
    "f2": POSE_F2,
    "release": POSE_RELEASE,
}


class TaskState:
    """Stores an in-memory task request and status for the web UI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.request = "idle"
        self.status = {"state": "idle", "message": "任务未启动", "seq": 0}
        self.detections = []
        self.detection_seq = 0
        self.detection_updated = 0.0

    def snapshot(self):
        with self.lock:
            return dict(self.status)

    def command(self, command):
        if command not in ("start", "stop"):
            raise ValueError("任务命令必须是 start 或 stop")
        with self.lock:
            if command == "start" and self.status["state"] in ("running", "stopping"):
                return dict(self.status)
            self.request = command
            self.status = {
                "state": "starting" if command == "start" else "stopping",
                "message": "任务正在启动" if command == "start" else "正在停止任务",
                "seq": self.status["seq"] + 1,
            }
            return dict(self.status)

    def take_request(self):
        with self.lock:
            request = self.request
            self.request = "idle"
            return request

    def payload(self):
        with self.lock:
            return {**self.status, "command": self.request}

    def publish_detections(self, detections):
        with self.lock:
            self.detections = detections
            self.detection_seq += 1
            self.detection_updated = time.time()

    def detection_snapshot(self):
        with self.lock:
            return {
                "detections": list(self.detections),
                "detection_seq": self.detection_seq,
                "detection_updated": self.detection_updated,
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
            if command == "start" and self.status["state"] in ("starting", "running", "stopping"):
                return dict(self.status)
            if command == "stop" and self.status["state"] in ("idle", "complete", "error"):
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
    """Executes one sorting cycle, adjusting belt motion from live detections."""

    def __init__(self, uart, state, pose_sender, detection_reader, initial_pose=None):
        self.uart = uart
        self.state = state
        self.pose_sender = pose_sender
        self.detection_reader = detection_reader
        self.phase = "initial"
        self.deadline = 0.0
        self.target_id = None
        self.pose = dict(initial_pose) if initial_pose is not None else None
        self.stopping = False
        self.returning = False
        self.next_phase = None
        self.after_move_delay = 0.0
        self.current_speed = None
        self.last_status = None
        self.stop_requested = False

    def _set_speed(self, speed):
        if speed != self.current_speed:
            self.uart.setTransSpeed(speed)
            self.current_speed = speed

    def _set_status(self, state, message):
        if (state, message) != self.last_status:
            self.state.set_status(state, message)
            self.last_status = (state, message)

    def start(self):
        self.stopping = False
        self.returning = False
        self._set_speed(0.0)
        self._set_status("running", "进入初始姿态2")
        self._move("initial", wait_after=2.0)

    def stop(self):
        self.stopping = True
        self.stop_requested = True
        self._set_speed(0.0)
        self._set_status("stopping", "停止传送带并返回俯瞰摄像姿态")

    def _move(self, name, wait_after=0.0):
        target = dict(WAYPOINTS[name])
        self.uart.setArmActions(self._rows(self.pose or target, target))
        self.pose = target
        if self.pose_sender is not None:
            self.pose_sender(target)
        self.phase = "move_wait"
        self.next_phase = name
        self.after_move_delay = wait_after
        state = "stopping" if self.stopping else "running"
        self._set_status(state, f"正在移动到 {name}")

    @staticmethod
    def _rows(start, end):
        steps = max(1, max(abs(end[j] - start[j]) for j in range(1, 7)) // 40 + 1)
        count = min(10, steps + 1)
        return tuple(
            tuple(start[j] + round((end[j] - start[j]) * i / (count - 1)) for j in range(1, 7))
            + (0,)
            for i in range(count)
        )

    def tick(self):
        if self.stop_requested:
            if self.uart.getArmActionsBusy():
                return
            self.stop_requested = False
            self._move("camera", wait_after=0.0)
            return
        if self.phase == "move_wait":
            if self.uart.getArmActionsBusy():
                return
            self.phase = "delay"
            self.deadline = time.monotonic() + self.after_move_delay
            if self.after_move_delay == 0:
                self._after_waypoint()
            return
        if self.phase == "delay":
            if time.monotonic() < self.deadline:
                return
            self._after_waypoint()
            return
        if self.phase == "stop_wait":
            if self.uart.getArmActionsBusy():
                return
            self._set_status("idle", "任务已停止，机械臂在俯瞰摄像姿态")
            self.phase = "idle"
            return
        if self.phase == "search":
            self._search_target()
        elif self.phase == "align":
            self._align_target()
        elif self.phase == "grip_wait" and time.monotonic() >= self.deadline:
            self.uart.setArmAngle(1, CLOSED)
            self.pose[1] = CLOSED
            if self.pose_sender is not None:
                self.pose_sender(self.pose)
            self._move("f1")
        elif self.phase == "waypoint_delay" and time.monotonic() >= self.deadline:
            if self.next_phase == "f1":
                self._move("f2")
            else:
                self._move("release")
        elif self.phase == "release_wait" and time.monotonic() >= self.deadline:
            self.uart.setArmAngle(1, OPEN)
            self.pose[1] = OPEN
            if self.pose_sender is not None:
                self.pose_sender(self.pose)
            self.returning = True
            self._move("f2")
        elif self.phase == "return_wait" and time.monotonic() >= self.deadline:
            self._move("f1", wait_after=2.0)

    def _after_waypoint(self):
        name = self.next_phase
        if name == "initial":
            self._move("camera", 0.0)
        elif name == "camera":
            self.phase = "search"
            self._set_status("running", "俯瞰摄像，搜索传送带上的黄色方块")
        elif name == "belt3":
            self.deadline = time.monotonic() + 2.0
            self.phase = "grip_wait"
            self._set_status("running", "到达传送带3姿态，2秒后夹紧")
        elif name == "f1":
            if self.returning:
                self._move("camera", 2.0)
            else:
                self.deadline = time.monotonic() + 2.0
                self.phase = "waypoint_delay"
        elif name == "f2":
            if self.stopping:
                self._move("camera", 0.0)
            elif self.returning:
                self.deadline = time.monotonic() + 2.0
                self.phase = "return_wait"
            else:
                self.deadline = time.monotonic() + 2.0
                self.phase = "waypoint_delay"
        elif name == "release":
            self._set_status("running", "释放方块")
            self.deadline = time.monotonic() + 2.0
            self.phase = "release_wait"
        elif name == "camera":
            if self.stopping:
                self._set_status("idle", "任务已停止，机械臂在俯瞰摄像姿态")
                self.phase = "idle"
            elif self.returning:
                self._set_status("complete", "黄色方块已分拣，机械臂返回俯瞰摄像姿态")
                self.phase = "idle"
            else:
                self.phase = "search"
                self._set_status("running", "俯瞰摄像，搜索传送带上的黄色方块")

    def _search_target(self):
        detection = self.detection_reader()
        if (
            detection is None
            or detection.get("detection_seq", 0) == 0
            or time.time() - detection.get("detection_updated", 0.0) > 1.5
        ):
            self._set_speed(0.0)
            self._set_status("running", "等待首帧目标检测结果")
            return
        objects = [
            item for item in detection.get("detections", [])
            if item.get("label") in ("cube_yellow", "yellow")
            and BELT_X[0] <= item.get("center", [2, 2])[0] <= BELT_X[1]
            and BELT_Y[0] <= item.get("center", [2, 2])[1] <= BELT_Y[1]
        ]
        if not objects:
            self._set_speed(-BELT_SPEED)
            self._set_status("running", "传送带负向运行，搜索黄色方块")
            return
        target = max(objects, key=lambda item: item.get("score", 0.0))
        self.target_id = None
        self.phase = "align"
        self._set_status("running", "闭环调整黄色方块到传送带3点位")
        self._align_target()

    def _align_target(self):
        detection = self.detection_reader()
        if (
            detection is None
            or detection.get("detection_seq", 0) == 0
            or time.time() - detection.get("detection_updated", 0.0) > 1.5
        ):
            self._set_speed(0.0)
            return
        target = self._find_target(detection)
        if target is None:
            self._set_speed(0.0)
            self.phase = "search"
            self._set_status("running", "目标丢失，重新搜索黄色方块")
            return
        y = target["center"][1]
        delta = y - BELT_3_Y
        if abs(delta) <= TARGET_TOLERANCE_Y:
            self._set_speed(0.0)
            self._move("belt3")
            return
        self._set_speed(-BELT_SPEED if delta > 0 else BELT_SPEED)

    def _find_target(self, detection):
        if detection is None:
            return None
        candidates = [
            item for item in detection.get("detections", [])
            if item.get("label") in ("cube_yellow", "yellow")
            and BELT_X[0] <= item.get("center", [2, 2])[0] <= BELT_X[1]
            and BELT_Y[0] <= item.get("center", [2, 2])[1] <= BELT_Y[1]
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda item: item.get("score", 0.0))

