"""Exercises voice configuration, ASR requests, and the sorting state machine."""

import io
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arm_motion
import task_pick
import voice


class Clock:
    def __init__(self):
        self.value = 100.0

    def monotonic(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class FakeUart:
    def __init__(self):
        self.angles = []
        self.speeds = []
        self.sensors = SimpleNamespace(ges=SimpleNamespace(gesture=0))

    def setArmAngle(self, joint, angle):
        self.angles.append((joint, angle))

    def setTransSpeed(self, speed):
        self.speeds.append(speed)


class FakeState:
    def __init__(self):
        self.events = []

    def set_status(self, state, message):
        self.events.append((state, message))


class FakeVoice:
    def __init__(self):
        self.played = []
        self.playing = False
        self.listening = False
        self.listen_duration = None
        self.listen_count = 0
        self.result = None
        self.cancelled = 0
        self.closed = False

    def play(self, name):
        self.played.append(name)
        self.playing = True

    def is_playing(self):
        return self.playing

    def finish_audio(self):
        self.playing = False

    def start_listening(self, duration):
        self.listening = True
        self.listen_duration = duration
        self.listen_count += 1
        self.result = None

    def provide_result(self, text, error=None):
        self.result = {"text": text, "error": error}

    def take_result(self):
        result = self.result
        self.result = None
        return result

    def cancel(self):
        self.cancelled += 1
        self.playing = False
        self.listening = False
        self.result = None

    def close(self):
        self.closed = True
        self.cancel()


class FakeResponse:
    def __init__(self, payload, status=200):
        self.status = status
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        if isinstance(self.payload, bytes):
            return self.payload
        return json.dumps(self.payload).encode("utf-8")


class AsrClientTests(unittest.TestCase):
    def test_transcribe_posts_multipart_file_with_bearer_token(self):
        with patch.object(
            voice, "urlopen", return_value=FakeResponse({"text": " 黄色 "})
        ) as mocked:
            client = voice.AsrClient(
                "https://api.deepseek.com/v1/tools/asr", "secret-key"
            )
            text = client.transcribe(b"RIFF-test-wav")
        self.assertEqual(text, "黄色")
        request = mocked.call_args.args[0]
        self.assertEqual(
            request.full_url, "https://api.deepseek.com/v1/tools/asr"
        )
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-key")
        self.assertTrue(
            request.get_header("Content-type").startswith(
                "multipart/form-data; boundary="
            )
        )
        self.assertIn(b'name="file"; filename="command.wav"', request.data)
        self.assertIn(b"RIFF-test-wav", request.data)
        self.assertEqual(mocked.call_args.kwargs["timeout"], voice.ASR_TIMEOUT)

    def test_transcribe_reports_http_error(self):
        error = HTTPError(
            "https://api.deepseek.com/v1/tools/asr",
            503,
            "busy",
            {},
            io.BytesIO(b'{"error":"busy"}'),
        )
        with patch.object(voice, "urlopen", side_effect=error):
            client = voice.AsrClient("https://example.test/asr", "key")
            with self.assertRaisesRegex(voice.VoiceError, "HTTP 503"):
                client.transcribe(b"wav")

    def test_from_env_requires_url_and_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as caught:
                voice.VoiceService.from_env()
        self.assertIn("ASR_URL", str(caught.exception))
        self.assertIn("ASR_API_KEY", str(caught.exception))

    def test_from_env_uses_default_input_device(self):
        env = {
            "ASR_URL": "https://example.test/asr",
            "ASR_API_KEY": "key",
        }
        with patch.dict(os.environ, env, clear=True):
            service = voice.VoiceService.from_env()
        self.assertEqual(service.device_index, 1)
        self.assertEqual(service.asr.url, "https://example.test/asr")


class ColorMatchingTests(unittest.TestCase):
    def test_matches_six_color_words(self):
        for color in ("黄色", "绿色", "蓝色", "红色", "橙色", "紫色"):
            with self.subTest(color=color):
                self.assertEqual(task_pick.match_color(f"请拿{color}方块"), color)

    def test_returns_none_when_no_color_matches(self):
        self.assertIsNone(task_pick.match_color("今天天气不错"))
        self.assertIsNone(task_pick.match_color(""))


class DetectionSnapshotTests(unittest.TestCase):
    def test_frame_size_and_expiry_follow_the_latest_detections(self):
        state = task_pick.TaskState()
        items = [{"label": "cube_blue", "score": 0.92, "box": [10, 20, 130, 140]}]
        with patch.object(task_pick.time, "time", return_value=100.0) as now:
            state.publish_detections(items, [700, 500])
            now.return_value += 1.0
            snapshot = state.detection_snapshot()
            self.assertEqual(snapshot["frame_size"], [700, 500])
            self.assertEqual(snapshot["detections"], items)
            self.assertEqual(snapshot["detection_ttl"], task_pick.DETECTION_MAX_AGE - 1)
            now.return_value += task_pick.DETECTION_MAX_AGE
            self.assertEqual(state.detection_snapshot()["detection_ttl"], 0.0)
            state.publish_detections([])
            snapshot = state.detection_snapshot()
            self.assertIsNone(snapshot["frame_size"])
            self.assertEqual(snapshot["detections"], [])
            self.assertEqual(snapshot["detection_ttl"], task_pick.DETECTION_MAX_AGE)


class TaskRunnerTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        time_patch = patch.object(
            task_pick, "time", SimpleNamespace(monotonic=self.clock.monotonic)
        )
        self.addCleanup(time_patch.stop)
        time_patch.start()
        self.uart = FakeUart()
        self.state = FakeState()
        self.voice = FakeVoice()
        self.detection = {"detection_seq": 0, "detections": []}
        self.poses = []
        self.runner = task_pick.TaskRunner(
            self.uart,
            self.state,
            lambda pose: self.poses.append(dict(pose)),
            lambda: dict(self.detection),
            initial_pose=task_pick.POSE_BELT_3,
            voice=self.voice,
        )

    def finish_move(self):
        target = dict(self.runner.motion.target)

        def reached():
            current = self.runner.motion.current_pose()
            return all(current[joint] == target[joint] for joint in target)

        if reached():
            self.clock.advance(0.001)
            self.runner.tick()
            return
        for _ in range(5000):
            self.clock.advance(arm_motion.MOVE_INTERVAL)
            self.runner.tick()
            if reached():
                return
        self.fail("分拣动作未在限定步数内完成")

    def start_until_listening(self):
        self.runner.start()
        self.finish_move()
        self.assertEqual(self.voice.played, ["unit_ready"])
        self.voice.finish_audio()
        self.runner.tick()
        self.assertEqual(self.runner.phase, "listen_wait")

    def start_until_search(self, color="绿色"):
        self.start_until_listening()
        self.voice.provide_result(f"请分拣{color}方块")
        self.runner.tick()
        self.assertEqual(self.voice.played[-1], "new_product_options")
        self.voice.finish_audio()
        self.runner.tick()
        self.assertEqual(self.runner.phase, "search")

    def test_camera_sequence_plays_audio_then_records_voice(self):
        self.runner.start()
        self.assertEqual(self.runner.phase, "move_wait")
        self.assertEqual(self.runner.next_phase, "camera")
        self.assertEqual(self.uart.speeds, [0.0])

        self.finish_move()
        self.assertEqual(self.voice.played, ["unit_ready"])
        self.assertEqual(self.runner.phase, "play_wait")
        self.runner.tick()
        self.assertFalse(self.voice.listening)

        self.voice.finish_audio()
        self.runner.tick()
        self.assertEqual(self.runner.phase, "listen_wait")
        self.assertTrue(self.voice.listening)
        self.assertEqual(self.voice.listen_duration, 1.8)

    def test_full_color_sorting_flow(self):
        self.start_until_search("绿色")

        self.detection = {"detection_seq": 1, "detections": []}
        self.runner.tick()
        self.assertEqual(self.uart.speeds[-1], -0.018)
        self.assertEqual(self.runner.phase, "search")

        self.detection = {
            "detection_seq": 2,
            "detections": [
                {"label": "cube_yellow", "score": 0.99, "center": [0.5, 0.70]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.runner.phase, "search")
        self.assertEqual(self.uart.speeds[-1], -0.018)

        self.detection = {
            "detection_seq": 3,
            "detections": [
                {"label": "cube_green", "score": 0.80, "center": [0.5, 0.70]},
                {"label": "cube_green", "score": 0.90, "center": [0.5, 0.72]},
            ],
        }
        self.runner.tick()
        self.assertEqual(self.runner.phase, "align")
        self.assertEqual(self.uart.speeds[-1], -0.018)

        self.detection = {
            "detection_seq": 4,
            "detections": [
                {"label": "cube_green", "score": 0.90, "center": [0.5, 0.40]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.uart.speeds[-1], 0.018)

        self.detection = {
            "detection_seq": 5,
            "detections": [
                {"label": "cube_green", "score": 0.90, "center": [0.5, 0.56]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.uart.speeds[-1], 0.0)
        self.assertEqual(self.runner.align_mode, "settle")
        self.clock.advance(task_pick.PULSE_SETTLE)
        self.detection = {
            "detection_seq": 6,
            "detections": [
                {"label": "cube_green", "score": 0.90, "center": [0.5, 0.56]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.voice.played[-1], "product_received")
        self.assertEqual(self.runner.phase, "play_wait")

        self.voice.finish_audio()
        self.runner.tick()
        self.assertEqual(self.runner.next_phase, "belt3")
        self.assertEqual(self.runner.phase, "move_wait")

        self.finish_move()
        self.assertEqual(self.runner.phase, "grip_wait")
        self.runner.tick()
        self.assertNotIn((1, task_pick.CLOSED), self.uart.angles)
        self.clock.advance(task_pick.STEP_DELAY)
        self.runner.tick()
        self.assertEqual(self.uart.angles[-1], (1, task_pick.CLOSED))
        self.assertEqual(self.runner.phase, "post_grip_delay")

        self.clock.advance(task_pick.STEP_DELAY)
        self.runner.tick()
        self.assertEqual(self.runner.next_phase, "f1")
        self.finish_move()
        self.assertEqual(self.runner.phase, "waypoint_delay")
        self.clock.advance(task_pick.STEP_DELAY)
        self.runner.tick()
        self.assertEqual(self.runner.next_phase, "f2")
        self.finish_move()
        self.assertEqual(self.runner.phase, "waypoint_delay")
        self.clock.advance(task_pick.STEP_DELAY)
        self.runner.tick()
        self.assertEqual(self.runner.next_phase, "release")
        self.finish_move()
        self.assertEqual(self.runner.phase, "release_wait")
        self.clock.advance(task_pick.STEP_DELAY)
        self.runner.tick()
        self.assertEqual(self.uart.angles[-1], (1, task_pick.OPEN))
        self.assertEqual(self.voice.played[-1], "mission_accomplished")
        self.assertEqual(self.runner.phase, "play_wait")

        self.voice.finish_audio()
        self.runner.tick()
        self.assertTrue(self.runner.returning)
        self.assertEqual(self.runner.next_phase, "f2")
        self.finish_move()
        self.assertEqual(self.runner.next_phase, "f1")
        self.finish_move()
        self.assertEqual(self.runner.next_phase, "camera")
        self.finish_move()
        self.assertEqual(self.runner.phase, "idle")
        self.assertEqual(self.state.events[-1][0], "complete")
        self.assertIn("绿色", self.state.events[-1][1])

        self.assertTrue(
            all(speed in (-0.018, 0.0, 0.018) for speed in self.uart.speeds)
        )
        self.assertEqual(
            self.voice.played,
            [
                "unit_ready",
                "new_product_options",
                "product_received",
                "mission_accomplished",
            ],
        )
        for pose in self.poses[-3:]:
            self.assertEqual(pose[1], task_pick.OPEN)

    def test_waypoint_move_interpolates_arm_at_200_units_per_second(self):
        self.runner.start()
        self.assertEqual(self.runner.phase, "move_wait")
        self.assertEqual(self.runner.next_phase, "camera")
        start = self.runner.motion.current_pose()
        self.clock.advance(arm_motion.MOVE_INTERVAL)
        self.runner.tick()
        current = self.runner.motion.current_pose()
        self.assertEqual(current[3], start[3] + 10)
        self.assertEqual(current[4], start[4] - 10)
        self.assertEqual(current[5], task_pick.POSE_OVERHEAD_CAMERA_3[5])
        self.assertEqual(current[6], start[6])
        self.assertNotEqual(current[3], task_pick.POSE_OVERHEAD_CAMERA_3[3])
        self.finish_move()
        self.assertEqual(
            self.runner.motion.current_pose()[3],
            task_pick.POSE_OVERHEAD_CAMERA_3[3],
        )
        self.assertEqual(self.voice.played, ["unit_ready"])

    def test_detection_freshness_tolerates_slow_inference(self):
        detection = {"detection_seq": 1, "detections": []}
        self.assertTrue(self.runner._detection_fresh(detection))
        self.clock.advance(2.0)
        self.assertTrue(self.runner._detection_fresh(detection))
        self.clock.advance(0.6)
        self.assertFalse(self.runner._detection_fresh(detection))
        self.assertTrue(
            self.runner._detection_fresh({"detection_seq": 2, "detections": []})
        )
        self.assertEqual(task_pick.STEP_DELAY, 0.2)
        self.assertEqual(task_pick.DETECTION_MAX_AGE, 2.5)

    def test_fine_alignment_uses_pulses_and_adapts_gain(self):
        self.start_until_search("蓝色")
        self.detection = {
            "detection_seq": 1,
            "detections": [
                {"label": "cube_blue", "score": 0.90, "center": [0.5, 0.60]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.runner.phase, "align")
        self.assertEqual(self.runner.align_mode, "pulse")
        self.assertEqual(self.uart.speeds[-1], -task_pick.BELT_SPEED)
        first_duration = self.runner.align_pulse_duration
        self.assertGreaterEqual(first_duration, task_pick.PULSE_MIN)
        self.assertLessEqual(first_duration, task_pick.PULSE_MAX)

        self.clock.advance(first_duration * 0.5)
        self.runner.tick()
        self.assertEqual(self.runner.align_mode, "pulse")
        self.assertEqual(self.uart.speeds[-1], -task_pick.BELT_SPEED)

        self.clock.advance(first_duration * 0.5)
        self.runner.tick()
        self.assertEqual(self.uart.speeds[-1], 0.0)
        self.assertEqual(self.runner.align_mode, "settle")

        self.detection = {
            "detection_seq": 2,
            "detections": [
                {"label": "cube_blue", "score": 0.90, "center": [0.5, 0.57]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.runner.align_mode, "settle")

        self.clock.advance(task_pick.PULSE_SETTLE)
        self.detection = {
            "detection_seq": 3,
            "detections": [
                {"label": "cube_blue", "score": 0.90, "center": [0.5, 0.57]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.runner.align_mode, "pulse")
        self.assertEqual(self.uart.speeds[-1], -task_pick.BELT_SPEED)
        self.assertLess(self.runner.align_pulse_duration, first_duration)

        self.clock.advance(self.runner.align_pulse_duration)
        self.runner.tick()
        self.assertEqual(self.uart.speeds[-1], 0.0)
        self.assertEqual(self.runner.align_mode, "settle")
        self.clock.advance(task_pick.PULSE_SETTLE)
        self.detection = {
            "detection_seq": 4,
            "detections": [
                {"label": "cube_blue", "score": 0.90, "center": [0.5, 0.555]}
            ],
        }
        self.runner.tick()
        self.assertEqual(self.voice.played[-1], "product_received")
        self.assertEqual(self.runner.phase, "play_wait")
        self.assertTrue(
            all(speed in (-0.018, 0.0, 0.018) for speed in self.uart.speeds)
        )

    def test_unmatched_voice_waits_for_gesture_and_retries(self):
        self.start_until_listening()
        self.voice.provide_result("", error="ASR 网络请求失败")
        self.runner.tick()
        self.assertEqual(self.voice.played[-1], "on_hold")
        self.assertEqual(self.runner.phase, "play_wait")

        self.voice.finish_audio()
        self.runner.tick()
        self.assertEqual(self.runner.phase, "gesture_wait")
        self.runner.tick()
        self.assertEqual(self.runner.phase, "gesture_wait")

        self.uart.sensors.ges.gesture = 3
        self.runner.tick()
        self.assertEqual(self.uart.sensors.ges.gesture, 0)
        self.assertEqual(self.voice.played[-1], "unit_ready")
        self.voice.finish_audio()
        self.runner.tick()
        self.assertEqual(self.runner.phase, "listen_wait")
        self.assertEqual(self.voice.listen_count, 2)

    def test_stop_cancels_voice_and_returns_to_camera(self):
        self.start_until_listening()
        self.runner.stop()
        self.assertGreaterEqual(self.voice.cancelled, 1)
        self.assertEqual(self.uart.speeds[-1], 0.0)
        self.runner.tick()
        self.assertEqual(self.runner.next_phase, "camera")
        self.finish_move()
        self.assertEqual(self.runner.phase, "idle")
        self.assertEqual(self.state.events[-1][0], "idle")
        self.runner.close()
        self.assertTrue(self.voice.closed)


if __name__ == "__main__":
    unittest.main()
