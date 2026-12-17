import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ServeThreadsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.prefix = Path(self.directory.name)
        (self.prefix / 'bin').mkdir()
        (self.prefix / 'models').mkdir()
        (self.prefix / 'models/model.gguf').touch()
        server = self.prefix / 'bin/llama-server'
        server.write_text('#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n')
        server.chmod(0o755)

    def serve(self, *args, env=None):
        return subprocess.run(
            ['bash', str(ROOT / 'serve'), '--no-spec', '--no-resume', *args],
            env={**os.environ, 'OPENSET_LLM_HOME': str(self.prefix), **(env or {})},
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_default_threads_do_not_exceed_nproc_or_physical_cores(self):
        result = self.serve()
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        threads = int(argv[argv.index('-t') + 1])
        self.assertGreaterEqual(threads, 1)
        self.assertLessEqual(threads, os.cpu_count() or threads)
        self.assertIn(f'threads: {threads}/', result.stderr)

    def test_explicit_threads_override_default_and_warn_above_physical(self):
        result = self.serve('--threads', '999')
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        self.assertEqual(argv[argv.index('-t') + 1], '999')
        self.assertIn('exceeds', result.stderr)

    def test_default_threads_respect_taskset_affinity_cap(self):
        if shutil.which('taskset') is None:
            self.skipTest('taskset not available')
        result = subprocess.run(
            ['taskset', '-c', '0', 'bash', str(ROOT / 'serve'), '--no-spec', '--no-resume'],
            env={**os.environ, 'OPENSET_LLM_HOME': str(self.prefix)},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        self.assertEqual(argv[argv.index('-t') + 1], '1')


if __name__ == '__main__':
    unittest.main()
