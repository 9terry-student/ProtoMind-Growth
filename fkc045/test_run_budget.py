import json
import sys
import tempfile
import unittest
import zipfile
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest.mock import patch

from fkc045 import run


class RunnerBudgetTests(unittest.TestCase):
    def test_worker_rejects_cpu_overrun_after_finalizing_archive(self):
        class WorkerExit(Exception):
            pass

        real_zip = zipfile.ZipFile
        for before_close, after_close in ((1.999, 2.1), (2.0004, 2.0004)):
            with self.subTest(before_close=before_close), tempfile.TemporaryDirectory() as directory:
                used = 0.0

                class MeteredZip(real_zip):
                    def __enter__(self):
                        nonlocal used
                        used = before_close
                        return super().__enter__()

                    def __exit__(self, *exc):
                        nonlocal used
                        super().__exit__(*exc)
                        used = after_close

                out = Path(directory)
                (out / "progress").mkdir()
                proto = {"execution": {"watchdog_interval_sec": 30}}
                with patch.object(run.zipfile, "ZipFile", MeteredZip), \
                        patch.object(run.time, "process_time", lambda: used), \
                        patch.object(run.os, "_exit", side_effect=WorkerExit):
                    with self.assertRaises(WorkerExit):
                        run.run_seed_worker((45077, proto, 0.3, directory, [], 2.0))
                record = json.loads((out / "progress" / "cpu_45077.json").read_bytes())
                self.assertTrue(record["exceeded"])

    def test_unreadable_sample_does_not_hide_cancellation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            sample = out / "progress" / "cpu_45077.json"
            read_bytes = Path.read_bytes

            def blocked_read(path):
                if path == sample:
                    raise PermissionError(path)
                return read_bytes(path)

            def run_workers(*args):
                sample.write_bytes(b"{}")
                raise BrokenProcessPool("worker stopped")

            with patch.object(Path, "read_bytes", blocked_read), \
                    patch.object(run, "ProcessPoolExecutor") as executor, \
                    patch.object(sys, "argv", self.pilot_args(out)):
                executor.return_value.__enter__.return_value.map.side_effect = run_workers
                with self.assertRaises(SystemExit):
                    run.main()
            report = json.loads((out / "ATTEMPT_CANCELLED.json").read_bytes())
            self.assertEqual(report["seeds_without_record"], [45077])
            self.assertEqual(report["seed_progress_records"], [{"file": sample.name, "unreadable": True}])

    def test_failed_sample_publish_does_not_prevent_completed_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)

            def run_workers(*args):
                (out / "seed_45077.zip").write_bytes(b"archive")
                with patch.object(run.os, "replace", side_effect=PermissionError):
                    run._write_progress(out / "progress" / "cpu_45077.json", 45077, 1.0, 2.0)
                return [{"seed": 45077, "seed_process_sec": 1.0}]

            with patch.object(run, "ProcessPoolExecutor") as executor, \
                    patch.object(sys, "argv", self.pilot_args(out)):
                executor.return_value.__enter__.return_value.map.side_effect = run_workers
                run.main()
            self.assertEqual(json.loads((out / "summary.json").read_bytes())["manifest"]["process_sec_total"], 1.0)
            self.assertTrue((out / "SHA256SUMS").is_file())

    @staticmethod
    def pilot_args(out):
        return ["fkc045.run", "--out-dir", str(out), "--pilot", "--studies", "E3", "--seeds", "45077", "--workers", "1"]
