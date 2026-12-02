"""Exercises UART framing and client startup without moving physical hardware."""

import contextlib
import io
import json
import struct
import sys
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
from arm_params import DEFAULT_POSE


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

    def test_startup_wire_sequence_and_complete_safe_stand(self):
        stand = arm_client.initialize_arm(self.uart)
        arm_client.apply_pose(self.uart, DEFAULT_POSE, stand)
        writes = self.serial.writes
        self.assertEqual(
            [data[1] for _, data in writes], [0x37, 0x1B, 0x1A, 0x1A, 0x1A]
        )
        self.assertGreaterEqual(writes[1][0] - writes[0][0], 1.0)
        self.assertGreaterEqual(writes[2][0] - writes[1][0] + 1e-9, 0.3)
        self.assertGreaterEqual(writes[3][0] - writes[2][0], 3.0)
        self.assertEqual(writes[1][1], frame(0x1B, b"\x01") + b"\0")
        self.assertEqual(
            writes[2][1],
            frame(0x1A, struct.pack("<B7H", 1, 500, 125, 500, 500, 500, 490, 0)) + b"\0",
        )
        self.assertEqual(
            writes[3][1],
            frame(0x1A, struct.pack("<B7H", 1, 500, 125, 500, 500, 500, 490, 0)) + b"\0",
        )
        self.assertEqual(
            writes[4][1],
            frame(0x1A, struct.pack("<B7H", 2, 500, 145, 500, 500, 500, 490, 0)) + b"\0",
        )

    def test_single_joint_updates_end_at_the_target(self):
        for angle in (520, 640):
            with self.subTest(angle=angle):
                self.uart.transmitSysHeart()
                target = dict(DEFAULT_POSE)
                target[1] = angle
                start = len(self.serial.writes)
                changed = arm_client.apply_pose(self.uart, target, DEFAULT_POSE)
                self.assertEqual(changed, [1])
                frames = [
                    struct.unpack("<B7H", data[3:-2])
                    for _, data in self.serial.writes[start:]
                    if data[1] == 0x1A
                ]
                self.assertEqual(
                    [row[0] for row in frames], list(range(1, len(frames) + 1))
                )
                self.assertEqual(frames[0][1], 500)
                self.assertEqual(frames[-1][1], angle)

    def test_multi_joint_group_ends_with_zero_on_both_rows(self):
        self.uart.transmitSysHeart()
        target = dict(DEFAULT_POSE)
        target.update({3: 480, 4: 520})
        arm_client.apply_pose(self.uart, target, DEFAULT_POSE)
        first, second = self.serial.writes[-2:]
        self.assertEqual(
            first[1],
            frame(0x1A, struct.pack("<B7H", 1, 500, 145, 500, 500, 500, 490, 0)) + b"\0",
        )
        self.assertEqual(
            second[1],
            frame(0x1A, struct.pack("<B7H", 2, 500, 145, 480, 520, 500, 490, 0)) + b"\0",
        )

    def test_unchanged_pose_does_not_resend_an_action(self):
        self.assertEqual(arm_client.apply_pose(self.uart, DEFAULT_POSE, DEFAULT_POSE), [])
        self.assertEqual(self.serial.writes, [])

    def test_live_updates_send_interpolated_groups(self):
        poses = []
        for angle in (510, 520, 530):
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

        args = SimpleNamespace(serial="fake", trace_serial=False, rate=30, rows=4)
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
        # Every live target becomes one four-row group that walks from the
        # previous target to the new one.
        self.assertEqual([row[0] for row in rows], [1, 2, 3, 4] * 3)
        self.assertEqual(
            [row[1] for row in rows],
            [500, 503, 507, 510, 510, 513, 517, 520, 520, 523, 527, 530],
        )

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
        args = SimpleNamespace(serial="fake", trace_serial=False, rate=10, rows=4)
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

        args = SimpleNamespace(serial="fake", trace_serial=False, rate=30, rows=4)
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
        self.assertEqual(len(actions), 13)
        self.assertEqual(
            [row[0] for row in rows],
            [1, 1, 2, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2],
        )
        self.assertEqual(
            [row[1:] for row in rows[1:3]],
            [
                (500, 125, 500, 500, 500, 490, 0),
                (500, 145, 500, 500, 500, 490, 0),
            ],
        )
        self.assertEqual(
            [row[1:] for row in rows[3:7]],
            [
                (500, 145, 500, 500, 500, 490, 0),
                (507, 145, 500, 500, 500, 490, 0),
                (513, 145, 500, 500, 500, 490, 0),
                (520, 145, 500, 500, 500, 490, 0),
            ],
        )
        self.assertEqual(
            [row[1:] for row in rows[7:11]],
            [
                (520, 145, 500, 500, 500, 490, 0),
                (520, 145, 493, 507, 500, 490, 0),
                (520, 145, 487, 513, 500, 490, 0),
                (520, 145, 480, 520, 500, 490, 0),
            ],
        )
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
        args = SimpleNamespace(serial="fake", trace_serial=False, rate=30, rows=4)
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
        for flags in ([], ["--yes"]):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", ["arm_client.py"] + flags),
                patch.object(arm_client, "wait_for_pose", return_value=far),
                patch("builtins.input", return_value="y") as prompt,
                patch.object(arm_client, "run_arm") as run,
            ):
                self.assertEqual(arm_client.main(), 1)
                prompt.assert_not_called()
                run.assert_not_called()


class BuildRowsTests(unittest.TestCase):
    def test_short_move_uses_the_requested_rows(self):
        previous = dict(DEFAULT_POSE)
        target = dict(DEFAULT_POSE)
        target[1] = 510
        group = arm_client.build_rows(previous, target, 4)
        self.assertEqual([row[0] for row in group], [500, 503, 507, 510])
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
        group = arm_client.build_rows(previous, target, 2)
        steps = [abs(later[4] - earlier[4]) for earlier, later in zip(group, group[1:])]
        self.assertTrue(all(step <= arm_client.MAX_STEP for step in steps))
        self.assertEqual(
            group[-1][:6], tuple(target[joint] for joint in range(1, 7))
        )

    def test_row_count_is_capped(self):
        previous = dict(DEFAULT_POSE)
        target = dict(DEFAULT_POSE)
        target[6] = 860
        group = arm_client.build_rows(previous, target, 6)
        self.assertEqual(len(group), arm_client.MAX_ROWS)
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


if __name__ == "__main__":
    unittest.main()
