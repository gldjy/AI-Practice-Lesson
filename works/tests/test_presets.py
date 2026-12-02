"""Exercises the action-group store and its HTTP endpoints."""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arm_server
from arm_params import DEFAULT_POSE

POSE = {1: 500, 2: 145, 3: 120, 4: 860, 5: 650, 6: 500}
OTHER = {1: 620, 2: 300, 3: 400, 4: 600, 5: 300, 6: 700}


def as_wire(pose):
    """Matches the string keys produced by JSON."""
    return {str(joint): angle for joint, angle in pose.items()}


class PresetStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / ".data" / "presets.json"

    def test_seeds_builtins_and_writes_the_file(self):
        store = arm_server.PresetStore(self.path)
        presets = store.snapshot()
        self.assertEqual([item["id"] for item in presets], ["stand", "bent"])
        self.assertTrue(all(item["builtin"] for item in presets))
        self.assertEqual(presets[0]["pose"], DEFAULT_POSE)
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["version"], 1)
        self.assertEqual(len(saved["presets"]), 2)

    def test_create_update_delete_round_trip(self):
        store = arm_server.PresetStore(self.path)
        created = store.create("抓取", POSE)
        self.assertFalse(created["builtin"])
        self.assertEqual(store.snapshot()[2]["pose"], POSE)

        store.update(created["id"], name="抓取 2", pose=OTHER)
        reopened = arm_server.PresetStore(self.path)
        item = reopened.snapshot()[2]
        self.assertEqual(item["name"], "抓取 2")
        self.assertEqual(item["pose"], OTHER)

        reopened.delete(created["id"])
        self.assertEqual(len(reopened.snapshot()), 2)
        self.assertEqual(len(arm_server.PresetStore(self.path).snapshot()), 2)

    def test_builtins_are_locked(self):
        store = arm_server.PresetStore(self.path)
        before = self.path.read_text(encoding="utf-8")
        for action in (
            lambda: store.update("stand", name="x"),
            lambda: store.update("bent", pose=OTHER),
            lambda: store.delete("stand"),
        ):
            with self.assertRaises(arm_server.PresetError) as caught:
                action()
            self.assertEqual(caught.exception.status, 403)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_rev_increments_and_persists(self):
        store = arm_server.PresetStore(self.path)
        self.assertEqual(store.payload()["rev"], 0)
        created = store.create("抓取", POSE)
        self.assertEqual(store.payload()["rev"], 1)
        store.update(created["id"], name="抓取 2")
        self.assertEqual(store.payload()["rev"], 2)
        store.delete(created["id"])
        self.assertEqual(store.payload()["rev"], 3)
        reopened = arm_server.PresetStore(self.path)
        self.assertEqual(reopened.payload()["rev"], 3)

    def test_corrupt_file_is_backed_up_and_reseeded(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json", encoding="utf-8")
        store = arm_server.PresetStore(self.path)
        self.assertEqual([item["id"] for item in store.snapshot()], ["stand", "bent"])
        self.assertTrue(self.path.with_suffix(".json.bak").exists())

    def test_invalid_inputs_are_rejected(self):
        store = arm_server.PresetStore(self.path)
        for name, pose in (("", POSE), ("x" * 40, POSE), ("ok", {1: 500})):
            with self.subTest(name=name, pose=pose):
                with self.assertRaises(arm_server.PresetError):
                    store.create(name, pose)


class PresetHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        store = arm_server.PresetStore(Path(self.temp.name) / "presets.json")
        patcher = patch.object(arm_server, "PRESETS", store)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.server = arm_server.ArmServer(("127.0.0.1", 0), arm_server.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data else {}
        request = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=2) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            return exc.code, json.load(exc)

    def test_list_create_update_delete(self):
        status, data = self.request("GET", "/api/presets")
        self.assertEqual(status, 200)
        self.assertEqual(data["rev"], 0)
        self.assertEqual([item["id"] for item in data["presets"]], ["stand", "bent"])

        status, data = self.request(
            "POST", "/api/presets", {"name": "抓取", "pose": POSE}
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["rev"], 1)
        created = [item for item in data["presets"] if not item["builtin"]]
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0]["name"], "抓取")
        self.assertEqual(created[0]["pose"], as_wire(POSE))
        preset_id = created[0]["id"]

        status, data = self.request(
            "PUT", f"/api/presets/{preset_id}", {"name": "抓取 2"}
        )
        self.assertEqual(status, 200)
        item = next(item for item in data["presets"] if item["id"] == preset_id)
        self.assertEqual(item["name"], "抓取 2")

        status, data = self.request(
            "PUT", f"/api/presets/{preset_id}", {"pose": OTHER}
        )
        self.assertEqual(status, 200)
        item = next(item for item in data["presets"] if item["id"] == preset_id)
        self.assertEqual(item["pose"], as_wire(OTHER))

        status, data = self.request("DELETE", f"/api/presets/{preset_id}")
        self.assertEqual(status, 200)
        self.assertEqual(len(data["presets"]), 2)

    def test_builtins_and_unknown_ids_are_rejected(self):
        status, _ = self.request("PUT", "/api/presets/stand", {"name": "x"})
        self.assertEqual(status, 403)
        status, _ = self.request("DELETE", "/api/presets/bent")
        self.assertEqual(status, 403)
        status, _ = self.request("DELETE", "/api/presets/missing")
        self.assertEqual(status, 404)

    def test_bad_body_and_pose_are_rejected(self):
        status, data = self.request("POST", "/api/presets", {"name": "", "pose": POSE})
        self.assertEqual(status, 400)
        self.assertIn("名称", data["error"])
        status, data = self.request("POST", "/api/presets", {"name": "x", "pose": {}})
        self.assertEqual(status, 400)
        status, data = self.request("POST", "/api/presets", {"name": "x"})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
