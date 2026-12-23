"""Exercises UART framing and client startup without moving physical hardware."""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arm_client
import arm_server
import arm_test
import uart as protocol
from arm_params import DEFAULT_POSE, VENDOR_STAND


def frame(address, payload=b""):
    """Builds a controller reply with the vendor checksum."""
    data = bytes([0x42, address, len(payload) + 4]) + payload
    return data + bytes([sum(data) % 256])


class Clock:
    def __init__(self):
        self.value = 100.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class RecordingSerial:
    def __init__(self, uart, clock, reply=True):
        self.uart = uart
        self.clock = clock
        self.reply = reply
        self.writes = []
        self.closed = False

    def write(self, data):
        self.writes.append((self.clock.now(), data))
        if self.reply:
            # Simulates ongoing sensor traffic, not an arm-completion reply.
            for byte in frame(0x01, struct.pack("<H", self.uart.sensors.errorCode)):
                self.uart.receiveHandle(bytes([byte]))
        return len(data)

    def close(self):
        self.closed = True


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        fake_time = SimpleNamespace(
            time=self.clock.now, monotonic=self.clock.now, sleep=self.clock.sleep
        )
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(protocol, "time", fake_time))
        contexts.enter_context(patch.object(arm_client, "time", fake_time))
        contexts.enter_context(patch.object(arm_test, "time", fake_time))
        self.output = contexts.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.uart = protocol.Uart("fake")
        self.uart.running = True
        self.serial = RecordingSerial(self.uart, self.clock)
        self.uart.serial = self.serial

    def feed(self, data):
        for byte in data:
            self.uart.receiveHandle(bytes([byte]))

    def test_first_heartbeat_is_immediate_and_rate_limited(self):
        self.uart.transmitSysHeart()
        self.uart.transmitSysHeart()
        self.assertEqual(len(self.serial.writes), 1)
        self.assertEqual(self.serial.writes[0][1], frame(0x37) + b"\0")
        self.clock.sleep(1.0)
        self.uart.transmitSysHeart()
        self.assertEqual(len(self.serial.writes), 2)

    def test_heartbeat_and_enable_keep_wire_time_and_parse_gap(self):
        self.uart.transmitFrame(protocol.USB_ADDR_HEART, None)
        self.uart.setEnable(True)
        first, second = self.serial.writes
        wire_time = len(first[1]) * 10 / self.uart.baudRate
        self.assertGreaterEqual(second[0] - first[0] + 1e-9, wire_time + 0.03)

    def test_four_byte_reply_is_accepted(self):
        self.feed(frame(0x37))
        self.assertTrue(self.uart.connect)
        self.assertEqual(self.uart.received_frames, 1)

    def test_bad_checksum_does_not_wedge_receiver(self):
        damaged = bytearray(frame(0x01, b"\0\0"))
        damaged[-1] ^= 0xFF
        self.feed(damaged)
        self.feed(frame(0x01, b"\x01\0"))
        self.assertTrue(self.uart.connect)
        self.assertEqual(self.uart.sensors.errorCode, 1)

    def test_board_fault_stops_commands(self):
        self.feed(frame(0x01, struct.pack("<H", 1 << 10)))
        self.assertTrue(self.uart.connect)
        with self.assertRaisesRegex(RuntimeError, "板间通信故障"):
            arm_client.check_uart(self.uart)

    def test_vendor_stand_constant_matches_the_vendor_group(self):
        self.assertEqual(arm_client.vendor_stand_pose(self.uart), VENDOR_STAND)

    def test_startup_distance_uses_the_vendor_stand(self):
        # The client always reaches the vendor stand first, so that pose is the
        # reference for how far the startup move goes.
        self.assertEqual(arm_client.large_deltas(VENDOR_STAND), {})
        self.assertIn(2, arm_client.large_deltas(DEFAULT_POSE))

    def test_startup_wire_sequence_and_complete_safe_stand(self):
        stand = arm_client.initialize_arm(self.uart)
        arm_client.apply_pose(self.uart, DEFAULT_POSE, stand)
        writes = self.serial.writes
        self.assertEqual(
            [data[1] for _, data in writes[:3]], [0x37, 0x1B, 0x1A]
        )
        self.assertEqual([data[1] for _, data in writes[3:]], [0x1A] * 10)
        self.assertGreaterEqual(writes[1][0] - writes[0][0], 1.0)
        self.assertGreaterEqual(writes[2][0] - writes[1][0] + 1e-9, 0.3)
        self.assertGreaterEqual(writes[3][0] - writes[2][0], 3.0)
        self.assertEqual(writes[1][1], frame(0x1B, b"\x01") + b"\0")
        rows = [struct.unpack("<B7H", data[3:-2]) for _, data in writes[2:]]
        # The group walks from the vendor stand to every joint of the new
        # initial pose; the roll and gripper move the most.
        self.assertEqual(rows[0][1:], (500, 125, 500, 500, 500, 490, 0))
        self.assertEqual(
            rows[-1][1:],
            tuple(DEFAULT_POSE[joint] for joint in range(1, 7)) + (0,),
        )
        self.assertEqual([row[0] for row in rows], [1] + list(range(1, 11)))

    def test_single_joint_updates_use_bounded_servo_commands(self):
        for angle in (520, 640):
            with self.subTest(angle=angle):
                self.uart.transmitSysHeart()
                target = dict(DEFAULT_POSE)
                target[1] = angle
                start = len(self.serial.writes)
                changed = arm_client.apply_pose(self.uart, target, DEFAULT_POSE)
                self.assertEqual(changed, [1])
                writes = self.serial.writes[start:]
                self.assertFalse(any(data[1] == 0x1A for _, data in writes))
                servos = [
                    struct.unpack("<BH", data[3:-2])
                    for _, data in writes
                    if data[1] == 0x1B
                ]
                self.assertTrue(all(joint == 1 for joint, _ in servos))
                self.assertEqual(servos[-1][1], angle)
                steps = [
                    abs(later[1] - earlier[1])
                    for earlier, later in zip([(1, DEFAULT_POSE[1])] + servos, servos)
                ]
                self.assertTrue(all(step <= arm_client.SERVO_STEP for step in steps))

    def test_multi_joint_group_ends_with_zero_on_both_rows(self):
        self.uart.transmitSysHeart()
        target = dict(DEFAULT_POSE)
        target.update({3: 480, 4: 520})
        arm_client.apply_pose(self.uart, target, DEFAULT_POSE)
        first, second = self.serial.writes[-2:]
        self.assertEqual(
            first[1],
            frame(0x1A, struct.pack("<B7H", 1, 575, 500, 500, 508, 508, 490, 0)) + b"\0",
        )
        self.assertEqual(
            second[1],
            frame(0x1A, struct.pack("<B7H", 2, 575, 500, 480, 520, 508, 490, 0)) + b"\0",
        )

    def test_unchanged_pose_does_not_resend_an_action(self):
        self.assertEqual(arm_client.apply_pose(self.uart, DEFAULT_POSE, DEFAULT_POSE), [])
        self.assertEqual(self.serial.writes, [])

    def test_live_single_joint_updates_use_servo_commands(self):
        poses = []
        for angle in (580, 590, 600):
            pose = dict(DEFAULT_POSE)
            pose[1] = angle
            poses.append(pose)
        remaining = iter(poses)
        self.uart.connect = True
        self.uart.timeDrop = self.clock.now()

        def next_pose(url):
            try:
                return next(remaining)
            except StopIteration:
                raise KeyboardInterrupt from None

        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=30, resync=0
        )
        with (
            patch.object(protocol, "Uart", return_value=self.uart),
            patch.object(self.uart, "start"),
            patch.object(self.uart, "stop"),
            patch.object(arm_client, "heartbeat"),
            patch.object(arm_client, "initialize_arm", return_value=DEFAULT_POSE),
            patch.object(arm_client, "fetch_pose", side_effect=next_pose),
            self.assertRaises(KeyboardInterrupt),
        ):
            arm_client.run_arm(args, "http://unused", DEFAULT_POSE)

        servos = [
            struct.unpack("<BH", data[3:-2])
            for _, data in self.serial.writes
            if data[1] == 0x1B
        ]
        self.assertEqual(servos, [(1, 580), (1, 590), (1, 600)])

    def test_busy_controller_waits_before_the_next_group(self):
        first = dict(DEFAULT_POSE)
        first.update({3: 480, 4: 520})
        second = dict(first)
        second.update({3: 460, 4: 540})
        poses = iter([first, second])
        self.uart.connect = True
        self.uart.timeDrop = self.clock.now()

        def next_pose(url):
            try:
                return next(poses)
            except StopIteration:
                raise KeyboardInterrupt from None

        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=30, resync=0
        )
        with (
            patch.object(protocol, "Uart", return_value=self.uart),
            patch.object(self.uart, "start"),
            patch.object(self.uart, "stop"),
            patch.object(arm_client, "heartbeat"),
            patch.object(arm_client, "initialize_arm", return_value=DEFAULT_POSE),
            patch.object(arm_client, "fetch_pose", side_effect=next_pose),
            self.assertRaises(KeyboardInterrupt),
        ):
            arm_client.run_arm(args, "http://unused", DEFAULT_POSE)

        rows = [
            struct.unpack("<B7H", data[3:-2])
            for _, data in self.serial.writes
            if data[1] == 0x1A
        ]
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            [row[1:] for row in rows],
            [
                (575, 500, 500, 508, 508, 490, 0),
                (575, 500, 480, 520, 508, 490, 0),
                (575, 500, 480, 520, 508, 490, 0),
                (575, 500, 460, 540, 508, 490, 0),
            ],
        )

    def test_stable_pose_resyncs_each_joint_once(self):
        target = dict(DEFAULT_POSE)
        target[1] = 520
        calls = 0
        self.uart.connect = True
        self.uart.timeDrop = self.clock.now()

        def stable_pose(url):
            nonlocal calls
            calls += 1
            if calls > 60:
                raise KeyboardInterrupt
            return target

        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=10, resync=3.0
        )
        with (
            patch.object(protocol, "Uart", return_value=self.uart),
            patch.object(self.uart, "start"),
            patch.object(self.uart, "stop"),
            patch.object(arm_client, "heartbeat"),
            patch.object(arm_client, "initialize_arm", return_value=DEFAULT_POSE),
            patch.object(arm_client, "fetch_pose", side_effect=stable_pose),
            self.assertRaises(KeyboardInterrupt),
        ):
            arm_client.run_arm(args, "http://unused", DEFAULT_POSE)

        servos = [
            struct.unpack("<BH", data[3:-2])
            for _, data in self.serial.writes
            if data[1] == 0x1B
        ]
        self.assertEqual(servos[:4], [(1, 561), (1, 547), (1, 534), (1, 520)])
        self.assertEqual(
            servos[4:],
            [(1, 520), (2, 500), (3, 500), (4, 508), (5, 508), (6, 490)],
        )

    def test_multi_joint_group_does_not_need_a_resync(self):
        target = dict(DEFAULT_POSE)
        target.update({3: 480, 4: 520})
        calls = 0
        self.uart.connect = True
        self.uart.timeDrop = self.clock.now()

        def stable_pose(url):
            nonlocal calls
            calls += 1
            if calls > 35:
                raise KeyboardInterrupt
            return target

        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=10, resync=3.0
        )
        with (
            patch.object(protocol, "Uart", return_value=self.uart),
            patch.object(self.uart, "start"),
            patch.object(self.uart, "stop"),
            patch.object(arm_client, "heartbeat"),
            patch.object(arm_client, "initialize_arm", return_value=DEFAULT_POSE),
            patch.object(arm_client, "fetch_pose", side_effect=stable_pose),
            self.assertRaises(KeyboardInterrupt),
        ):
            arm_client.run_arm(args, "http://unused", DEFAULT_POSE)

        servos = [data for _, data in self.serial.writes if data[1] == 0x1B]
        self.assertEqual(servos, [])

    def test_fetch_pose_uses_wifi_tolerant_timeout(self):
        with patch.object(arm_client, "urlopen") as mocked:
            mocked.side_effect = TimeoutError("timed out")
            with self.assertRaises(TimeoutError):
                arm_client.fetch_pose("http://unused")
        self.assertEqual(mocked.call_args.kwargs["timeout"], 5.0)

    def test_transient_fetch_error_retries_after_short_delay(self):
        calls = []

        def flaky_pose(url):
            calls.append(self.clock.now())
            if len(calls) == 1:
                raise TimeoutError("timed out")
            raise KeyboardInterrupt

        self.uart.connect = True
        self.uart.timeDrop = self.clock.now()
        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=10, resync=0
        )
        with (
            patch.object(protocol, "Uart", return_value=self.uart),
            patch.object(self.uart, "start"),
            patch.object(self.uart, "stop"),
            patch.object(arm_client, "heartbeat"),
            patch.object(arm_client, "initialize_arm", return_value=DEFAULT_POSE),
            patch.object(arm_client, "fetch_pose", side_effect=flaky_pose),
            self.assertRaises(KeyboardInterrupt),
        ):
            arm_client.run_arm(args, "http://unused", DEFAULT_POSE)

        self.assertEqual(len(calls), 2)
        self.assertGreaterEqual(calls[1] - calls[0], arm_client.RETRY_DELAY)
        self.assertLess(calls[1] - calls[0], 1.0)

    def test_http_updates_reach_uart_and_interrupt_still_resets(self):
        server = arm_server.ArmServer(("127.0.0.1", 0), arm_server.Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        single = dict(DEFAULT_POSE)
        single[1] = 520
        multi = dict(single)
        multi.update({3: 480, 4: 520})
        updates = iter([single, single, multi])
        fetch = arm_client.fetch_pose

        def publish_and_fetch(url):
            try:
                pose = next(updates)
            except StopIteration:
                raise KeyboardInterrupt from None
            request = Request(
                base + "/api/pose",
                data=json.dumps({"pose": pose}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(request, timeout=2) as response:
                self.assertEqual(response.status, 200)
            return fetch(url)

        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=30, resync=0
        )
        try:
            with (
                patch.object(arm_server, "STATE", arm_server.PoseState(DEFAULT_POSE)),
                patch.object(protocol, "Uart", return_value=self.uart),
                patch.object(self.uart, "start"),
                patch.object(arm_client, "heartbeat"),
                patch.object(arm_client, "fetch_pose", side_effect=publish_and_fetch),
                self.assertRaises(KeyboardInterrupt),
            ):
                arm_client.run_arm(args, base, DEFAULT_POSE)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

        actions = [data for _, data in self.serial.writes if data[1] == 0x1A]
        rows = [struct.unpack("<B7H", data[3:-2]) for data in actions]
        self.assertEqual(len(actions), 15)
        self.assertEqual(rows[0][1:], (500, 125, 500, 500, 500, 490, 0))
        self.assertEqual(
            rows[10][1:],
            tuple(DEFAULT_POSE[joint] for joint in range(1, 7)) + (0,),
        )
        self.assertEqual(
            [row[1:] for row in rows[11:13]],
            [
                (520, 500, 500, 508, 508, 490, 0),
                (520, 500, 480, 520, 508, 490, 0),
            ],
        )
        servos = [
            struct.unpack("<BH", data[3:-2])
            for _, data in self.serial.writes
            if data[1] == 0x1B and len(data[3:-2]) == 3
        ]
        self.assertEqual(servos, [(1, 561), (1, 547), (1, 534), (1, 520)])
        self.assertEqual(
            actions[-2],
            frame(0x1A, struct.pack("<B7H", 1, 665, 125, 500, 500, 400, 490, 1000))
            + b"\0",
        )
        self.assertEqual(
            actions[-1],
            frame(0x1A, struct.pack("<B7H", 2, 665, 125, 500, 500, 170, 490, 0)) + b"\0",
        )
        self.assertEqual(self.serial.writes[-1][1], frame(0x1B, b"\0") + b"\0")
        self.assertTrue(self.serial.closed)

    def test_vendor_initialization_matches_arm_tester_frames(self):
        arm_client.initialize_arm(self.uart)
        client_frames = [data for _, data in self.serial.writes]
        reference = protocol.Uart("fake")
        reference.running = True
        reference.serial = RecordingSerial(reference, self.clock)
        tester = arm_test.ArmTester(
            reference, SimpleNamespace(step=20, settle=3.0, no_limits=False)
        )
        with patch("builtins.input", return_value=""):
            self.assertTrue(tester.init_arm())
        self.assertEqual(client_frames, [data for _, data in reference.serial.writes])

    def test_no_reply_never_enables_or_moves_arm(self):
        self.serial.reply = False
        with self.assertRaisesRegex(TimeoutError, "未收到下位机有效回包"):
            arm_client.initialize_arm(self.uart)
        self.assertEqual([data[1] for _, data in self.serial.writes], [0x37])

    def test_heartbeat_failure_reaches_control_loop(self):
        with patch.object(self.serial, "write", side_effect=OSError("disconnected")):
            arm_client.heartbeat(self.uart, threading.Event())
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            arm_client.check_uart(self.uart)

    def test_receive_failure_reaches_control_loop(self):
        self.serial.read = lambda count: (_ for _ in ()).throw(OSError("read failed"))
        self.uart.serialThread()
        with self.assertRaisesRegex(RuntimeError, "read failed"):
            arm_client.check_uart(self.uart)

    def test_short_write_is_reported(self):
        with (
            patch.object(self.serial, "write", return_value=2),
            self.assertRaises(protocol.serial.SerialTimeoutException),
        ):
            self.uart.setEnable(True)

    def test_stale_connection_blocks_pose(self):
        self.feed(frame(0x37))
        self.clock.sleep(5.1)
        with self.assertRaises(ConnectionError):
            arm_client.apply_pose(self.uart, DEFAULT_POSE)
        self.assertEqual(self.serial.writes, [])

    def test_startup_failure_closes_without_reset_commands(self):
        args = SimpleNamespace(
            serial="fake", trace_serial=False, rate=30, resync=0
        )
        with (
            patch.object(protocol, "Uart", return_value=self.uart),
            patch.object(self.uart, "start"),
            patch.object(arm_client, "heartbeat"),
            patch.object(arm_client, "initialize_arm", side_effect=TimeoutError("no reply")),
        ):
            self.assertEqual(arm_client.run_arm(args, "http://unused", DEFAULT_POSE), 1)
        self.assertTrue(self.serial.closed)
        self.assertFalse(self.uart.running)
        self.assertEqual(self.serial.writes, [])

    def test_far_pose_requires_force_even_with_interactive_confirmation(self):
        far = dict(DEFAULT_POSE)
        far[3] = 200
        defaults = [
            "--server", "http://127.0.0.1:8000",
            "--camera", "0",
            "--model-dir", "model",
        ]
        for flags in ([], ["--yes"]):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", ["arm_client.py"] + defaults + flags),
                patch.object(arm_client, "wait_for_pose", return_value=far),
                patch("builtins.input", return_value="y") as prompt,
                patch.object(arm_client, "run_arm") as run,
            ):
                self.assertEqual(arm_client.main(), 1)
                prompt.assert_not_called()
                run.assert_not_called()

    def test_missing_client_defaults_report_error(self):
        missing_file = Path(__file__).resolve().parent / ".env.missing"
        with (
            patch.object(sys, "argv", ["arm_client.py"]),
            patch.dict(os.environ, {}, clear=True),
            patch.object(arm_client, "ENV_FILE", missing_file),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as caught,
        ):
            arm_client.main()
        self.assertNotEqual(caught.exception.code, 0)
        for name in ("ARM_SERVER", "ARM_CAMERA", "ARM_MODEL_DIR"):
            self.assertIn(name, stderr.getvalue())

    def test_env_file_supplies_client_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / ".env"
            env_path.write_text(
                "ARM_SERVER=http://127.0.0.1:8000\n"
                "ARM_CAMERA=0\n"
                "ARM_MODEL_DIR=/models/test\n",
                encoding="utf-8",
            )
            with (
                patch.object(sys, "argv", ["arm_client.py", "--dry-run"]),
                patch.dict(os.environ, {}, clear=True),
                patch.object(arm_client, "ENV_FILE", env_path),
                patch.object(
                    arm_client, "wait_for_pose", return_value=DEFAULT_POSE
                ) as wait,
                patch.object(arm_client, "run_dry"),
            ):
                self.assertEqual(arm_client.main(), 0)
                self.assertEqual(os.environ["ARM_CAMERA"], "0")
                self.assertEqual(os.environ["ARM_MODEL_DIR"], "/models/test")
            wait.assert_called_once_with("http://127.0.0.1:8000")

    def test_cli_overrides_env_file(self):
        with tempfile.TemporaryDirectory() as temp:
            env_path = Path(temp) / ".env"
            env_path.write_text(
                "ARM_SERVER=http://127.0.0.1:8000\n"
                "ARM_CAMERA=0\n"
                "ARM_MODEL_DIR=/models/test\n",
                encoding="utf-8",
            )
            with (
                patch.object(
                    sys,
                    "argv",
                    ["arm_client.py", "--server", "http://10.0.0.2:9000", "--dry-run"],
                ),
                patch.dict(os.environ, {}, clear=True),
                patch.object(arm_client, "ENV_FILE", env_path),
                patch.object(
                    arm_client, "wait_for_pose", return_value=DEFAULT_POSE
                ) as wait,
                patch.object(arm_client, "run_dry"),
            ):
                self.assertEqual(arm_client.main(), 0)
            wait.assert_called_once_with("http://10.0.0.2:9000")


class BuildRowsTests(unittest.TestCase):
    def test_short_move_uses_two_rows(self):
        previous = dict(DEFAULT_POSE)
        target = dict(DEFAULT_POSE)
        target[1] = previous[1] + 10
        group = arm_client.build_rows(previous, target)
        self.assertEqual(len(group), 2)
        self.assertEqual(
            group[0][:6], tuple(previous[joint] for joint in range(1, 7))
        )
        self.assertEqual(
            group[-1][:6], tuple(target[joint] for joint in range(1, 7))
        )

    def test_large_move_adds_rows_to_keep_steps_small(self):
        previous = dict(DEFAULT_POSE)
        target = dict(DEFAULT_POSE)
        target[4] = 860
        group = arm_client.build_rows(previous, target)
        steps = [abs(later[3] - earlier[3]) for earlier, later in zip(group, group[1:])]
        self.assertEqual(len(group), 10)
        self.assertTrue(all(step <= arm_client.MAX_STEP for step in steps))
        self.assertEqual(
            group[-1][:6], tuple(target[joint] for joint in range(1, 7))
        )

    def test_row_cap_can_exceed_the_target_step(self):
        previous = dict(DEFAULT_POSE)
        target = dict(DEFAULT_POSE)
        target[6] = 860
        group = arm_client.build_rows(previous, target)
        steps = [abs(later[5] - earlier[5]) for earlier, later in zip(group, group[1:])]
        self.assertEqual(len(group), arm_client.MAX_ROWS)
        # The controller takes ten rows, so a longer move has to take bigger
        # steps. MAX_STEP is a target, not a guarantee.
        self.assertGreater(max(steps), arm_client.MAX_STEP)
        self.assertEqual(
            group[-1][:6], tuple(target[joint] for joint in range(1, 7))
        )


class ConcurrentWriteTests(unittest.TestCase):
    def test_heartbeat_and_arm_writes_never_overlap(self):
        uart = protocol.Uart("fake")
        uart.running = True
        active = 0
        maximum = 0
        guard = threading.Lock()
        barrier = threading.Barrier(3)
        errors = []

        def write(data):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.01)
            with guard:
                active -= 1
            return len(data)

        def send(address, data):
            try:
                barrier.wait(timeout=2)
                uart.transmitFrame(address, data)
            except (OSError, threading.BrokenBarrierError) as exc:
                errors.append(exc)

        uart.serial = SimpleNamespace(write=write)
        threads = [
            threading.Thread(target=send, args=(protocol.USB_ADDR_HEART, None)),
            threading.Thread(target=send, args=(protocol.USB_ADDR_ARM_SERVO, b"\x01")),
        ]
        for thread in threads:
            thread.start()
        barrier.wait(timeout=2)
        for thread in threads:
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(maximum, 1)

    def test_heartbeat_waits_for_the_whole_action_group(self):
        uart = protocol.Uart("fake")
        uart.running = True
        blocked = threading.Event()
        release = threading.Event()
        first_write = threading.Event()
        addresses = []

        def write(data):
            if data[1] == protocol.USB_ADDR_ARM_ACTIONS[0] and not first_write.is_set():
                first_write.set()
                blocked.set()
                release.wait(timeout=2)
            addresses.append(data[1])
            return len(data)

        uart.serial = SimpleNamespace(write=write)
        group = (
            (500, 145, 500, 500, 500, 490, 0),
            (520, 145, 500, 500, 500, 490, 0),
        )
        sender = threading.Thread(target=uart.setArmActions, args=(group,))
        sender.start()
        self.assertTrue(blocked.wait(timeout=2))
        heartbeat = threading.Thread(target=uart.transmitSysHeart)
        heartbeat.start()
        time.sleep(0.05)
        self.assertEqual(addresses, [])
        release.set()
        sender.join(timeout=2)
        heartbeat.join(timeout=2)
        self.assertFalse(sender.is_alive())
        self.assertFalse(heartbeat.is_alive())
        self.assertEqual(
            addresses,
            [protocol.USB_ADDR_ARM_ACTIONS[0], protocol.USB_ADDR_ARM_ACTIONS[0], 0x37],
        )


if __name__ == "__main__":
    unittest.main()
