#!/usr/bin/env python
"""Rate-limited joint motion for the physical arm and task runner."""

import math


GRIPPER_JOINT = 1
ARM_JOINTS = (2, 3, 4, 5, 6)
MOVE_SPEED = 200.0  # Protocol units per second.
MOVE_INTERVAL = 0.05  # Idle retry period; active frames are paced by UART.
MAX_STEP_TIME = 0.2  # Covers one full serial frame cycle at 200 units/s.


def normalize_target(pose):
    """Returns an integer joint-angle mapping for all six joints."""
    return {joint: int(round(pose[joint])) for joint in range(1, 7)}


class MotionFollower:
    """Moves arm joints toward a target at a fixed maximum joint speed.

    The gripper is sent immediately because it is a discrete open/close action,
    not part of the slow travel path. Each call to advance() sends only joints
    whose rounded target changed, keeping the serial stream small.
    """

    def __init__(self, initial_pose=None, speed=MOVE_SPEED, interval=MOVE_INTERVAL):
        self.speed = float(speed)
        self.interval = float(interval)
        self.last_time = None
        if initial_pose is None:
            self.current = None
            self.target = None
            self.sent = None
        else:
            pose = normalize_target(initial_pose)
            self.current = dict(pose)
            self.target = dict(pose)
            self.sent = dict(pose)

    def set_target(self, pose):
        """Sets a new pose; a new move starts from the current pose."""
        target = normalize_target(pose)
        if self.current is None:
            self.current = dict(target)
            self.target = dict(target)
            self.sent = dict(target)
            self.last_time = None
            return
        was_idle = not self.is_busy()
        self.target = target
        if was_idle:
            self.last_time = None

    def set_gripper(self, value, uart):
        """Sends a gripper angle immediately and keeps it out of interpolation."""
        value = int(round(value))
        if self.current is None:
            return
        if self.sent[GRIPPER_JOINT] != value:
            uart.setArmAngle(GRIPPER_JOINT, value)
        self.sent[GRIPPER_JOINT] = value
        self.current[GRIPPER_JOINT] = value
        self.target[GRIPPER_JOINT] = value

    def hold(self):
        """Stops interpolation at the current rounded pose."""
        if self.current is None:
            return
        pose = normalize_target(self.current)
        self.current = dict(pose)
        self.target = dict(pose)
        self.sent = dict(pose)
        self.last_time = None

    def is_busy(self):
        """Returns whether any joint still differs from the target pose."""
        if self.current is None:
            return False
        return any(
            self.current[joint] != self.target[joint] for joint in range(1, 7)
        )

    def current_pose(self):
        """Returns a copy of the current joint pose."""
        return None if self.current is None else dict(self.current)

    def advance(self, now, uart):
        """Advances one tick and sends changed joints; returns what was sent."""
        changed = {}
        if self.current is None:
            return changed

        if self.target[GRIPPER_JOINT] != self.sent[GRIPPER_JOINT]:
            value = self.target[GRIPPER_JOINT]
            uart.setArmAngle(GRIPPER_JOINT, value)
            self.sent[GRIPPER_JOINT] = value
            self.current[GRIPPER_JOINT] = value
            changed[GRIPPER_JOINT] = value

        if self.last_time is None:
            dt = self.interval
        else:
            dt = min(max(now - self.last_time, 0.0), MAX_STEP_TIME)
        self.last_time = now
        if dt <= 0:
            return changed

        step = self.speed * dt
        for joint in ARM_JOINTS:
            delta = self.target[joint] - self.current[joint]
            if delta == 0:
                continue
            if abs(delta) <= step:
                self.current[joint] = self.target[joint]
            else:
                self.current[joint] = round(
                    self.current[joint] + math.copysign(step, delta), 9
                )
            rounded = int(round(self.current[joint]))
            if rounded != self.sent[joint]:
                uart.setArmAngle(joint, rounded)
                self.sent[joint] = rounded
                changed[joint] = rounded
        return changed
