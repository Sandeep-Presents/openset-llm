import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ServeThreads(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        (self.home / 'bin').mkdir()
        (self.home / 'models').mkdir()
        (self.home / 'models/model.gguf').touch()
        server = self.home / 'bin/llama-server'
        server.write_text('#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n')
        server.chmod(0o755)
        nproc = self.home / 'bin/nproc'
        nproc.write_text('#!/bin/sh\necho "$LOGICAL"\n')
        nproc.chmod(0o755)
        # Point just the topology reads at fixtures, leaving the launcher's argument handling intact.
        self.serve = self.home / 'serve'
        self.serve.write_text((ROOT / 'serve').read_text()
                              .replace('/proc/self/status', './status')
                              .replace('/sys/devices/system/cpu/', './'))

    def threads(self, logical, allowed, *args):
        (self.home / 'status').write_text(f'Cpus_allowed_list:\t{allowed}\n')
        env = dict(os.environ, OPENSET_LLM_HOME=str(self.home), LOGICAL=str(logical),
                   PATH=str(self.home / 'bin') + os.pathsep + os.environ['PATH'])
        result = subprocess.run(['bash', str(self.serve), '--no-spec', *args], env=env, cwd=self.home,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        threads = int(argv[argv.index('-t') + 1])
        self.assertIn(f'threads: {threads},', result.stderr)
        return threads

    def core(self, *cpus):
        siblings = ','.join(map(str, cpus))
        for cpu in cpus:
            topology = self.home / f'cpu{cpu}/topology'
            topology.mkdir(parents=True)
            (topology / 'thread_siblings_list').write_text(siblings + '\n')

    def test_smt_and_explicit_override(self):
        for cpu in range(12):
            self.core(cpu, cpu + 12)
        self.assertEqual(self.threads(24, '0-23'), 12)
        self.assertEqual(self.threads(24, '0-23', '--threads', '24'), 24)

    def test_count_only_cores_in_affinity_mask(self):
        self.core(0, 4)
        self.core(1, 5)
        self.core(2, 6)
        self.core(3, 7)
        self.assertEqual(self.threads(4, '0-1,4,7'), 3)
        self.assertEqual(self.threads(4, '4-7'), 4)
        self.assertEqual(self.threads(2, '0-7'), 2)

    def test_incomplete_topology_keeps_nproc(self):
        self.core(0, 1)
        self.assertEqual(self.threads(4, '0-3'), 4)

    def test_no_smt_keeps_all_cores(self):
        for cpu in range(4):
            self.core(cpu)
        self.assertEqual(self.threads(4, '0-3'), 4)
