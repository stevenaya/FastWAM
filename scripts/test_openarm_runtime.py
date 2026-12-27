"""CPU contract tests against the OpenArm runtime (protocol 5) and the real policy node."""

import contextlib
import io
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openarm_policy_runtime import ModelSession, Observation, Prior, serve_connection
from openarm_policy_runtime import wire as model_wire
from open_eval.policy_server import FastWAMBackend, parse_args
from open_eval.rtc import ExecutionRTC
from scripts.check_openarm_runtime import build_request, write_ring

try:  # The workspace policy node; its tests are skipped where it is not importable.
    import pyarrow as pa
    from dora_openarm_local_policy_server import protocol, wire
    from dora_openarm_local_policy_server.config import Config
    from dora_openarm_local_policy_server.session import Session
    from dora_openarm_local_policy_server.shm_ring import SharedMemoryRingWriter
except ImportError:
    Session = None

CAMERAS = ("head_left", "wrist_left", "wrist_right")
STEP, MS = 33_333_333, 1_000_000
T0 = 1_800_000_000_000_000_000


class FakePolicy:
    def __init__(self):
        self.processor = SimpleNamespace(shape_meta={"images": [
            {"key": key, "raw_shape": [3, 2, 3]} for key in CAMERAS
        ]})
        self.cfg = SimpleNamespace(data=SimpleNamespace(train=SimpleNamespace(num_frames=33)))
        self.steps = 10
        self.observations, self.priors, self.used_steps = [], [], []

    def predict(self, obs, **rtc):
        self.observations.append(obs)
        self.priors.append(rtc)
        self.used_steps.append(self.steps)
        actions = obs["state"] + np.arange(32, dtype=np.float32)[:, None] * 0.001
        return {"actions": actions.tolist(), "fps": 30, "checkpoint_step": 100000, "latency_ms": 1.0}


def observation(**extra):
    """Two history rows, oldest first; the model must read the last one."""
    return Observation(
        prompt="task", timestamp=123,
        images={"camera_" + key: np.stack([np.zeros((2, 3, 3), np.uint8),
                                           np.full((2, 3, 3), i + 1, np.uint8)])
                for i, key in enumerate(CAMERAS)},
        image_dt_ns=(-STEP, 0),
        state={"qpos": np.stack([np.full(16, 0.1), np.full(16, 0.2)]).astype(np.float32)},
        state_dt_ns=(-STEP, 0), **extra,
    )


def sent(rows, frozen):
    """The prior as the caller sends it: rows on the model's own row times."""
    return Prior(dt_ns=tuple(STEP * row for row in range(len(rows))), actions={"qpos": rows}, frozen=frozen)


def converse(session, requests):
    """Send ``requests`` over a real socket to the runtime's loop; return its replies."""
    client, server = socket.socketpair()
    with client, server:
        channel = model_wire.Channel(client)
        for request in requests:
            channel.send(request)
        client.shutdown(socket.SHUT_WR)
        serve_connection(model_wire.Channel(server), session)
        server.shutdown(socket.SHUT_WR)
        replies = []
        while (reply := channel.receive()) is not None:
            replies.append(model_wire.arrays(reply))
    return replies


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.policy = FakePolicy()
        self.backend = FastWAMBackend(self.policy, checkpoint="/run/weights.pt")

    def rtc_backend(self, **options):
        return FastWAMBackend(self.policy, rtc=ExecutionRTC(32, **options))

    def test_current_frame_full_absolute_actions_and_steps(self):
        result = self.backend.predict(observation(params={"denoising_steps": 4}))
        seen = self.policy.observations[0]
        self.assertEqual(list(seen), ["state", "prompt", "head_left", "wrist_left", "wrist_right"])
        np.testing.assert_array_equal(seen["state"], np.full(16, 0.2, np.float32))
        np.testing.assert_array_equal(seen["wrist_right"], np.full((2, 3, 3), 3, np.uint8))
        self.assertEqual(result.actions["qpos"].shape, (32, 16))
        self.assertIsNone(result.dt_ns)
        self.assertEqual(result.log["denoising_steps"], 4)
        self.assertEqual(self.policy.priors, [{}])
        # A request that does not name the setting uses the configured value again.
        self.backend.predict(observation())
        self.assertEqual(self.policy.used_steps, [4, 10])

    def test_card(self):
        card = ModelSession(self.backend).card.to_wire()
        parts = [{"name": "right", "size": 8}, {"name": "left", "size": 8}]
        self.assertEqual(card["name"], "fastwam")
        self.assertEqual(card["checkpoint"], "/run/weights.pt")
        self.assertEqual(card["action"], {"fields": ["qpos"], "parts": parts, "horizon": 32, "hz": 30,
                                          "offset": 0, "dt_ns": None, "origin_lag": 0})
        self.assertEqual(card["observation"]["images"],
                         {"cameras": ["camera_" + key for key in CAMERAS], "history_dt_ns": [0], "prepare": {}})
        self.assertEqual(card["observation"]["state"],
                         {"fields": ["qpos"], "history_dt_ns": [0], "parts": parts})
        self.assertEqual(card["capabilities"], {"prior": False})
        self.assertEqual([param["name"] for param in card["params"]], ["denoising_steps"])
        card = ModelSession(self.rtc_backend(ramp_steps=12, ramp_rate=1)).card.to_wire()
        self.assertTrue(card["capabilities"]["prior"])
        self.assertEqual({param["name"]: param["default"] for param in card["params"]},
                         {"denoising_steps": 10, "rtc_ramp_steps": 12, "rtc_ramp_rate": 1.0})

    def test_invalid_inputs_fail_before_model(self):
        with self.assertRaises(KeyError):
            self.backend.predict(Observation(
                prompt="task", timestamp=123, images={}, image_dt_ns=(0,),
                state={"qpos": np.zeros((1, 16), np.float32)}, state_dt_ns=(0,)))
        wrong = observation()
        wrong.images["camera_head_left"] = np.zeros((2, 4, 4, 3), np.uint8)
        with self.assertRaises(ValueError):
            self.backend.predict(wrong)
        wrong = observation()
        wrong.state["qpos"][-1, 0] = np.nan
        with self.assertRaises(ValueError):
            self.backend.predict(wrong)
        self.assertEqual(self.policy.observations, [])

    def test_prior_becomes_targets_and_update_weights(self):
        backend = self.rtc_backend(ramp_steps=3, ramp_rate=0)
        prior = np.repeat(np.arange(32, dtype=np.float32)[:, None], 16, axis=1)
        result = backend.predict(observation(prior=sent(prior, 2)))
        passed = self.policy.priors[-1]
        np.testing.assert_array_equal(passed["action_prior"], prior)
        # Exactly two rows are frozen: the ramp's zero point is the last of them.
        np.testing.assert_allclose(passed["action_update_weights"][:6], [0, 0, 1/3, 2/3, 1, 1])
        self.assertEqual((passed["rtc_mode"], passed["rtc_max_guidance_weight"]), ("inpaint", 10.0))
        self.assertEqual(result.log["rtc"]["frozen_steps"], 2)
        self.assertTrue(result.log["rtc"]["used"])

    def test_ramp_settings_per_request_and_exponential_shape(self):
        rtc = ExecutionRTC(32, ramp_steps=6, ramp_rate=5)
        prior = np.zeros((32, 16), np.float32)
        _, weights = rtc.prepare(sent(prior, 4), {})
        self.assertEqual(np.count_nonzero(weights == 0), 4)
        self.assertTrue((np.diff(weights[3:10]) >= 0).all() and weights[9] == 1)
        linear = np.arange(6) / 6
        self.assertTrue((weights[3:9][1:] > linear[1:]).all())  # Rate 5 rises faster than linear.
        _, weights = rtc.prepare(sent(prior, 4), {"rtc_ramp_steps": 0})
        np.testing.assert_array_equal(weights, [0] * 4 + [1] * 28)
        _, weights = rtc.prepare(sent(prior, 0), {"rtc_ramp_steps": 2, "rtc_ramp_rate": 0})
        np.testing.assert_array_equal(weights[:3], [0, 0.5, 1])  # Nothing frozen: start on the prior.
        _, weights = rtc.prepare(sent(prior, 31), {})
        np.testing.assert_array_equal(weights[:30], np.zeros(30))
        self.assertEqual(weights[30], 0)

    def test_short_prior_holds_its_last_row_and_bad_priors_are_refused(self):
        rtc = ExecutionRTC(32)
        short = np.repeat(np.arange(5, dtype=np.float32)[:, None], 16, axis=1)
        targets, _ = rtc.prepare(sent(short, 2), {})
        np.testing.assert_array_equal(targets[:, 0], [0, 1, 2, 3] + [4] * 28)
        for prior, frozen in ((np.zeros((32, 16)), 32), (np.zeros((32, 14)), 2), (np.zeros((0, 16)), 0)):
            with self.assertRaises(ValueError):
                rtc.prepare(sent(prior, frozen), {})
        self.assertEqual(rtc.prepare(None, {}), (None, None))

    def test_no_prior_constrains_nothing(self):
        backend = self.rtc_backend()
        result = backend.predict(observation())
        self.assertEqual(self.policy.priors, [{}])
        self.assertEqual(result.log["rtc"], {"enabled": True, "used": False, "mode": "inpaint",
                                             "max_guidance_weight": 10.0, "frozen_steps": 0})

    def test_warmup_exercises_the_constrained_sampler(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.npz"
            np.savez(path, state=np.full(16, 0.2, np.float32), prompt="task")
            backend = FastWAMBackend(self.policy, warmup_steps=2, warmup_sample=path,
                                      rtc=ExecutionRTC(32), rtc_mode="guided",
                                      rtc_max_guidance_weight=3.)
            backend.warmup()
        self.assertEqual(len(self.policy.observations), 2)
        self.assertEqual(self.policy.priors[0], {})
        self.assertEqual(self.policy.priors[1]["action_prior"].shape, (32, 16))
        self.assertEqual(self.policy.priors[1]["rtc_mode"], "guided")
        self.assertEqual(self.policy.priors[1]["rtc_max_guidance_weight"], 3.)
        np.testing.assert_array_equal(
            self.policy.priors[1]["action_update_weights"], np.linspace(0, 1, 32, dtype=np.float32)
        )

    def test_socket_loop_with_the_smoke_check_requests(self):
        """The offline GPU check's request builder is valid protocol 5 for this backend."""
        backend = self.rtc_backend()
        session = ModelSession(backend)
        single = observation()
        fields = {"qpos": single.state["qpos"][-1:], **{k: v[-1:] for k, v in single.images.items()}}
        with tempfile.TemporaryDirectory() as temp:
            store, described = write_ring(Path(temp) / "ring", fields)
            first = build_request(store, described, "task", 8, reset=True)
            prior = np.full((32, 16), 0.2, np.float32) + 0.5
            ready, result, timed, refused = converse(session, [
                {"ping": True}, first,
                build_request(store, described, "task", 9, prior=prior, frozen=3),
                {**build_request(store, described, "task", 10), "restart_execution": True}])
        self.assertTrue(ready["ready"])
        self.assertEqual((ready["protocol"], ready["card"]["protocol"]), (5, 5))
        self.assertEqual(set(result), {"id", "actions", "released", "debug"})
        self.assertEqual((result["id"], result["released"]), ("8", [8]))
        np.testing.assert_allclose(result["actions"]["qpos"], backend.predict(observation()).actions["qpos"])
        self.assertEqual(result["debug"]["log"]["rtc"]["used"], False)
        self.assertEqual(timed["debug"]["log"]["rtc"]["frozen_steps"], 3)
        self.assertIn("fastwam_predict_ms", timed["debug"]["log"])
        # A key the protocol does not know is an error, and the input is still released.
        self.assertIn("restart_execution", refused["error"])
        self.assertEqual((refused["id"], refused["released"]), ("10", [10]))

    def test_cli_rejects_invalid_and_removed_options(self):
        required = ["--run-dir", "/tmp/run", "--checkpoint", "/tmp/step.pt"]
        guided = parse_args([*required, "--rtc-mode", "guided", "--rtc-max-guidance-weight", "3"])
        self.assertEqual((guided.rtc_mode, guided.rtc_max_guidance_weight), ("guided", 3.))
        forward = parse_args([*required, "--trt-engine-dir", "/tmp/engines", "--trt-action", "forward"])
        self.assertEqual(forward.trt_action, "forward")
        executor = parse_args([*required, "--rtc-source", "executor", "--rtc-ramp-steps", "12",
                               "--rtc-ramp-rate", "1"])
        self.assertEqual((executor.rtc_ramp_steps, executor.rtc_ramp_rate), (12, 1.0))
        for extra in (["--denoising-steps", "0"], ["--warmup-steps", "1"],
                      ["--rtc-ramp-steps", "-1"], ["--rtc-ramp-rate", "nan"],
                      ["--rtc-max-guidance-weight", "-1"], ["--rtc-max-guidance-weight", "nan"],
                      ["--rtc-mode", "guided", "--compile-action-infer"],
                      ["--trt-action", "forward"],
                      ["--trt-engine-dir", "/tmp/engines", "--trt-action", "guided", "--compile-action-infer"],
                      ["--trt-engine-dir", "/tmp/engines", "--trt-action", "forward",
                       "--rtc-source", "executor", "--rtc-mode", "guided"],
                      # Execution settings belong to the policy node, not to the model.
                      ["--action-window-size", "0"], ["--arrow-memory-map"],
                      ["--transport", "dora"], ["--time-align-actions"],
                      ["--rtc-margin-ms", "10"], ["--rtc-max-lateness-ms", "50"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args([*required, *extra])


@unittest.skipIf(Session is None, "needs the workspace policy node and pyarrow on the import path")
class NodeWireTest(unittest.TestCase):
    """The node's real session against this backend through the real runtime."""

    def loop(self, *, rtc, **node):
        self.policy = FakePolicy()
        self.backend = FastWAMBackend(self.policy, rtc=ExecutionRTC(32, ramp_steps=4) if rtc else None)
        self.model = ModelSession(self.backend)
        self.handshake = protocol.parse_handshake(wire.unpack(wire.pack(self.model.handshake())))
        self.now = T0
        self.session = Session(Config(socket="unused", **node), self.handshake.card, clock=lambda: self.now)
        temp = tempfile.TemporaryDirectory()
        self.ring = SharedMemoryRingWriter(temp.name)
        for cleanup in (temp.cleanup, self.ring.close, self.model.close):
            self.addCleanup(cleanup)

    def observation(self, timestamp, value):
        """One observation as the observer sends it: the three cameras and the current state."""
        def table(rows):
            return pa.ListArray.from_arrays(pa.array([0, len(rows)], type=pa.int32()), rows)

        names = ["camera_" + key for key in CAMERAS]
        times = pa.array([timestamp], type=pa.int64())
        pixels = pa.FixedShapeTensorArray.from_numpy_ndarray(np.zeros((1, 2, 3, 3), np.uint8))
        images = pa.StructArray.from_arrays(
            [times, *[pixels for _ in names], pa.StructArray.from_arrays([times for _ in names], names)],
            ["timestamp_ns", *names, "source_timestamp_ns"])
        qpos = pa.array([[float(value)] * 16], type=pa.list_(pa.float32()))
        states = pa.StructArray.from_arrays(
            [times, pa.StructArray.from_arrays([qpos], ["qpos"]),
             pa.StructArray.from_arrays([times, times], ["right", "left"])],
            ["timestamp_ns", "state", "source_timestamp_ns"])
        return pa.StructArray.from_arrays(
            [pa.array([1], type=pa.int64()), pa.array(["fold the towel"]), pa.array([None], type=pa.string()),
             table(images), table(states)],
            ["id", "task_prompt", "phase_classifier_result", "images", "states"])

    def request(self, value, *, latency_ms=60, params=None):
        """One observation taken 15 ms ago: the node's context, the wire reply and the chunk."""
        timestamp = self.now - 15 * MS
        meta = {"reference_timestamp_ns": timestamp, "episode_number": 1, "episode_attempt_id": "attempt",
                "state_parts": ["right", "left"], "state_part_sizes": [8, 8]}
        written = self.ring.write(self.observation(timestamp, value), self.handshake.card.state_fields)
        context = self.session.prepare(meta, written, self.now, params)
        # Both ways through the encoding, as on the socket.
        reply = self.model.handle(wire.unpack(wire.pack(context.wire)))
        reply = wire.unpack(wire.pack(reply))
        chunk = self.session.complete(context, reply, self.now + latency_ms * MS)
        self.session.sent(chunk)
        return context, reply, chunk

    def executor_adopts(self, context, chunk, *, latency_ms=62):
        """Feed back the plan a real executor would publish for this chunk at 250 Hz."""
        rows = np.asarray(chunk["actions"]["qpos"], dtype=np.float32)
        times = np.asarray(chunk["timestamps_ns"], dtype=np.int64)
        received = context.sent_ns + latency_ms * MS
        start = received if times[0] == 0 else int(times[0])
        offsets = times - times[0]
        grid = np.arange(0, int(offsets[-1]) + 1, 4 * MS)
        positions = np.stack([np.interp(grid, offsets, column) for column in rows.T], axis=1)
        self.session.observe_receipts([{
            "chunk_id": context.request_id, "status": "adopted", "timestamp_ns": start,
            "received_timestamp_ns": received, "control_period_ns": 4 * MS,
            "plan": (start + grid, {"qpos": positions.astype(np.float32)}),
        }])
        return start, positions

    def test_card_is_what_the_node_acts_on(self):
        self.loop(rtc=True)
        card = self.handshake.card
        self.assertEqual((card.name, card.action_hz, card.horizon), ("fastwam", 30, 32))
        self.assertTrue(card.wants_prior)
        self.assertEqual((card.origin_lag, card.offset), (0, 0))
        self.assertEqual(card.cameras, tuple("camera_" + key for key in CAMERAS))
        self.assertEqual([param["name"] for param in card.raw["params"]],
                         ["denoising_steps", "rtc_ramp_steps", "rtc_ramp_rate"])
        self.assertEqual(self.session.mode, "aligned")
        self.assertTrue(self.session.gated)
        self.loop(rtc=False)
        self.assertFalse(self.handshake.card.wants_prior)
        self.assertFalse(self.session.gated)

    def test_the_executed_trajectory_reaches_the_sampler_as_the_prior(self):
        self.loop(rtc=True)
        # First chunk: a fresh start. No prior on the wire, nothing constrained.
        first, reply, chunk = self.request(0.0, params={"denoising_steps": 6})
        self.assertTrue(first.restart)
        self.assertNotIn("prior", first.wire)
        self.assertEqual(first.wire["params"], {"denoising_steps": 6})
        self.assertEqual(reply["actions"]["qpos"].shape, (32, 16))
        self.assertEqual((self.policy.priors, self.policy.used_steps), ([{}], [6]))
        start, executed = self.executor_adopts(first, chunk)

        # Second chunk: the node times the takeover and sends what the arms are doing.
        self.now = start + 300 * MS
        context, reply, chunk = self.request(0.09, params={"rtc_ramp_rate": 0})
        self.assertFalse(context.restart)
        sent_prior, takeover = context.wire["prior"], context.takeover
        prior, frozen = sent_prior["actions"]["qpos"], sent_prior["frozen"]
        self.assertEqual(frozen, -(-(takeover.expected_ns - takeover.origin_ns) // STEP))
        self.assertEqual(frozen, 3)
        # Each prior row is the executed trajectory at the time the request gives for it.
        when = context.observation_ns + np.asarray(sent_prior["dt_ns"]) - start
        expected = np.interp(when, np.arange(len(executed)) * 4 * MS, executed[:, 0])
        np.testing.assert_allclose(prior[:, 0], expected, atol=1e-5)

        # The model froze exactly those rows on exactly that trajectory.
        passed = self.policy.priors[-1]
        np.testing.assert_allclose(passed["action_prior"][: len(prior)], prior)
        np.testing.assert_allclose(passed["action_update_weights"][:7], [0, 0, 0, .25, .5, .75, 1])
        self.assertEqual(reply["debug"]["log"]["rtc"]["frozen_steps"], frozen)
        self.assertEqual(self.policy.used_steps[-1], 10)

        # And the node tells the executor which plan this chunk goes on from.
        meta = chunk["metadata"]
        self.assertEqual(meta["prior_chunk_id"], first.request_id)
        self.assertFalse(meta["reset"])


if __name__ == "__main__":
    unittest.main()
