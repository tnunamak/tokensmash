"""Tests for resweep live-session discovery and command emission.

Uses a synthetic /proc tree so classification is deterministic and never
depends on what is actually running.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from tokensmash.study import resweep


def _make_proc(root: Path, pid: str, cmdline: str, cwd: str = "/tmp/repo") -> None:
    d = root / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "cmdline").write_bytes(cmdline.replace(" ", "\x00").encode() + b"\x00")
    # symlink cwd; tolerate platforms without symlink support
    try:
        os.symlink(cwd, d / "cwd")
    except OSError:
        pass


class TestClassify(unittest.TestCase):
    def test_claude_resume_classified(self):
        self.assertEqual(
            resweep._classify("claude --dangerously-skip-permissions --resume abc123de-0000"),
            ("claude", "abc123de-0000"),
        )

    def test_codex_resume_classified(self):
        agent, sid = resweep._classify("node /x/codex resume 019e2cda-d411-78c0-bdea-a6be601d6434")
        self.assertEqual(agent, "codex")
        self.assertEqual(sid, "019e2cda-d411-78c0-bdea-a6be601d6434")

    def test_tokensmash_launcher_excluded(self):
        self.assertIsNone(resweep._classify("tokensmash launch claude -- --resume abc123de-0000"))

    def test_mcp_server_excluded(self):
        self.assertIsNone(resweep._classify("npm exec codex-mcp-server"))
        self.assertIsNone(resweep._classify("node .../codex-mcp-server/index.js"))

    def test_codex_vendored_inner_binary_excluded(self):
        # The inner musl binary must not double-count against the node wrapper.
        cl = "/x/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex resume 019e2cda"
        self.assertIsNone(resweep._classify(cl))

    def test_unrelated_process_ignored(self):
        self.assertIsNone(resweep._classify("vim /home/u/notes.md"))
        self.assertIsNone(resweep._classify("node /some/server.js"))


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.proc = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_discovers_and_dedupes(self):
        _make_proc(self.proc, "100", "claude --resume 11111111-aaaa-bbbb-cccc-000000000000", "/r/a")
        _make_proc(self.proc, "101", "node /x/codex resume 22222222-aaaa-bbbb-cccc-000000000000", "/r/b")
        # vendored inner codex for same session — must not add a second entry
        _make_proc(self.proc, "102",
                   "/x/codex-linux-x64/vendor/.../bin/codex resume 22222222-aaaa-bbbb-cccc-000000000000", "/r/b")
        # noise
        _make_proc(self.proc, "103", "npm exec codex-mcp-server", "/r/c")
        _make_proc(self.proc, "104", "tokensmash launch claude -- --resume 9", "/r/d")
        _make_proc(self.proc, "notapid", "ignored", "/r/e")

        sessions = resweep.discover_live_sessions(proc_root=str(self.proc))
        agents = sorted(s["agent"] for s in sessions)
        self.assertEqual(agents, ["claude", "codex"])
        sids = {s["session_id"] for s in sessions}
        self.assertIn("11111111-aaaa-bbbb-cccc-000000000000", sids)
        self.assertIn("22222222-aaaa-bbbb-cccc-000000000000", sids)

    def test_relaunch_commands(self):
        claude = {"agent": "claude", "session_id": "sid-c", "cwd": "/r"}
        codex = {"agent": "codex", "session_id": "sid-x", "cwd": "/r"}
        self.assertEqual(resweep.relaunch_command(claude), "tokensmash launch claude -- --resume sid-c")
        self.assertEqual(resweep.relaunch_command(codex), "tokensmash launch codex -- resume sid-x")
        self.assertIsNone(resweep.relaunch_command({"agent": "claude", "session_id": None}))

    def test_report_is_blanket_and_safe(self):
        _make_proc(self.proc, "200", "claude --resume aaaa1111-0000-0000-0000-000000000000", "/r/a")
        sessions = resweep.discover_live_sessions(proc_root=str(self.proc))
        text = resweep.report(sessions)
        # Emits commands, never executes; warns it is blanket.
        self.assertIn("tokensmash launch claude", text)
        self.assertIn("BLANKET", text)
        self.assertNotIn("kill", text.lower())

    def test_empty_proc(self):
        sessions = resweep.discover_live_sessions(proc_root=str(self.proc))
        self.assertEqual(sessions, [])


if __name__ == "__main__":
    unittest.main()
