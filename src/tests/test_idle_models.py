"""Idle worker lifecycle. Drive the timer without loading weights or waiting five minutes."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from acemusic.engine import Executor


class IdleModels(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.facts = []
        self.engine = Executor(SimpleNamespace(out=Path(temp.name), fixed_window=False), self.facts.append)
        self.engine.info["readiness"] = "ready"
        self.pipeline = self.engine.pipeline = Mock(staged=False)
        audio = Mock()
        self.pipeline.workers = {"lm": Mock(), "dit": audio, "decoder": audio}
        self.addCleanup(self.engine.close)

    def fire(self, timer):
        with patch("acemusic.engine.current_thread", return_value=timer):
            timer.function()

    def test_release_and_wake_on_next_batch(self):
        self.engine.arm_idle()
        timer = self.engine.idle_timer
        self.assertEqual(timer.interval, 300)
        self.fire(timer)
        self.pipeline.stop.assert_called_once_with("lm", "dit", "decoder")
        self.assertTrue(self.engine.sleeping)
        songs = [Mock(options={}, finished=True) for _ in range(2)]
        self.engine.execute(songs)
        self.pipeline.workers["dit"].wait_ready.assert_called_once()
        self.pipeline.run_group.assert_called_once_with(songs)
        self.assertEqual([f["data"] for f in self.facts if f["kind"] == "residency"],
                         ["sleeping", "loading", "loaded"])
        self.assertIsNotNone(self.engine.idle_timer)
        self.fire(timer)
        self.pipeline.stop.assert_called_once()

    def test_active_and_stale_timers_cannot_release(self):
        self.engine.arm_idle()
        timer = self.engine.idle_timer
        self.engine.executions = {"active": Mock()}
        self.fire(timer)
        self.engine.arm_idle()
        self.assertIsNone(self.engine.idle_timer)
        self.engine.executions.clear()
        self.engine.arm_idle()
        self.fire(timer)
        self.pipeline.stop.assert_not_called()

    def test_staged_wake_and_retry(self):
        self.pipeline.staged = True
        self.engine.sleeping = True
        self.pipeline.start.side_effect = [RuntimeError("load failed"), None]
        with self.assertRaises(RuntimeError):
            self.engine.restore_workers()
        self.assertTrue(self.engine.sleeping)
        self.engine.restore_workers()
        self.pipeline.start.assert_called_with("lm")
        self.assertFalse(self.engine.sleeping)
