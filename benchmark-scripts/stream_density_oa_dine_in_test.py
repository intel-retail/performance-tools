# SPDX-License-Identifier: Apache-2.0

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import AsyncMock, patch

import stream_density_oa_dine_in as oa


class DineInReadinessTest(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.bench = oa.DineInStreamDensity("compose.yaml", root)
        self.urlopen = self.enterContext(patch("urllib.request.urlopen"))
        self.clock = self.enterContext(patch.object(oa.time, "monotonic"))
        self.sleep = self.enterContext(patch.object(oa.time, "sleep"))

    def test_connection_reset_then_ready(self):
        self.clock.side_effect = [0, 0, 1, 6]
        response = self.urlopen.return_value
        response.__enter__.return_value.status = 200
        self.urlopen.side_effect = [ConnectionResetError(104, "Connection reset by peer"), response]
        self.bench._wait_for_ready()
        self.sleep.assert_called_once_with(5)

    def test_connection_resets_do_not_extend_deadline(self):
        self.clock.side_effect = [0, 294, 294, 299, 299, 300]
        self.urlopen.side_effect = ConnectionResetError()
        with self.assertRaisesRegex(TimeoutError, "API not ready after 300s"):
            self.bench._wait_for_ready()
        self.assertEqual(self.urlopen.call_count, 2)
        self.sleep.assert_called_with(1)


class DineInWindowTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.bench = oa.DineInStreamDensity("compose.yaml", root.name,
                                          init_duration=10, max_iterations=2)
        self.validator = self.enterContext(patch.object(oa, "DineInImageValidator"))
        self.batches = AsyncMock()
        self.validator.return_value.run_concurrent_validations = self.batches
        self.stop = self.enterContext(patch.object(self.bench, "_stop_services"))
        self.enterContext(patch.object(self.bench, "_clean_metrics_files"))
        self.enterContext(patch.object(self.bench, "_start_services"))
        self.enterContext(patch.object(self.bench, "_check_memory_safe", return_value=True))
        self.enterContext(patch.object(self.bench, "_wait_for_ready"))
        self.enterContext(patch.object(oa.psutil, "cpu_percent", return_value=0))
        self.sleep = self.enterContext(patch.object(oa.time, "sleep"))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_discard_warmup_and_repeat_full_batches_at_fixed_concurrency(self):
        async def validate(density, iteration, batch):
            if iteration:
                self.sleep.assert_called_once_with(10)
            return [{"success": True, "latency_ms": 100 if iteration else 90000}] * density

        self.batches.side_effect = validate
        result = self.bench.run()
        self.assertEqual([c.args for c in self.batches.await_args_list],
                         [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2),
                          (2, 2, 0), (2, 2, 1)])
        self.assertEqual(result.total_images_processed, 7)
        self.assertEqual(result.max_density, 2)
        self.assertEqual(result.best_iteration.avg_latency_ms, 100)
        self.assertEqual(self.output.getvalue().count("SWEEPING-START:"), 2)
        self.assertEqual(self.output.getvalue().count("SWEEPING-STOP:"), 2)
        self.stop.assert_called_once()

    def test_failed_warmup_aborts_before_measurement(self):
        self.batches.return_value = []
        with self.assertRaisesRegex(RuntimeError, "warmup"):
            self.bench.run()
        self.assertNotIn("SWEEPING-START", self.output.getvalue())
        self.stop.assert_called_once()

    def test_partial_batch_cannot_pass_on_successful_subset(self):
        good = {"success": True, "latency_ms": 100}
        self.batches.side_effect = [[good]] * 4 + [[good, {"success": False}]]
        with self.assertRaisesRegex(RuntimeError, "density 2"):
            self.bench.run()
        self.stop.assert_called_once()
