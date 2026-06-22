"""Mechanical resweep: relaunch live agent sessions through the wrapper.

A wrapper-class tool (Headroom) can only be applied at process launch — a
running agent cannot be retrofitted into the proxy. Sessions launched outside
the shell wrapper (or resumed with a bare `claude --resume` / `codex resume`)
therefore run unactuated even when their block is assigned "on", diluting the
ITT estimate (see study analyze coverage).

`resweep` enumerates currently-live agent processes and emits, for each, the
command to relaunch it THROUGH the launcher (`tokensmash launch ... --resume
<id>`), so the relaunch routes through the deterministic arm logic. It does
NOT kill or relaunch anything itself: the operator runs the emitted commands.

Crucial methodology rule: resweep is BLANKET — it emits a relaunch for every
live session, on-arm and off-arm alike (the launcher wraps on-arm sessions and
runs off-arm sessions plain). A blanket sweep is exogenous to the experiment;
hand-picking which sessions to relaunch would self-select the actuated sample
and bias the estimate. Run it whole or not at all.

Linux-only enumeration via /proc; on other platforms it returns an empty list
with a note (the wrapper-coverage problem still applies, but discovery isn't
implemented). Stdlib only.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# Agent command-line signatures → (agent_cli, regex capturing the session id).
# claude: `claude ... --resume <uuid>` or `--session-id <uuid>`.
# codex:  `codex resume <uuid>` or `codex ... resume <uuid>`.
_CLAUDE_ID = re.compile(r"--(?:resume|session-id)[ =]([0-9a-fA-F-]{8,})")
_CODEX_ID = re.compile(r"\bresume\b[ =]+([0-9a-fA-F-]{8,})")
_UUID = re.compile(r"\b([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b")


def _read_proc_cmdline(proc_dir: Path) -> str | None:
    try:
        raw = (proc_dir / "cmdline").read_bytes()
    except OSError:
        return None
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()


def _read_proc_cwd(proc_dir: Path) -> str | None:
    try:
        return os.readlink(proc_dir / "cwd")
    except OSError:
        return None


def _classify(cmdline: str) -> tuple[str, str | None] | None:
    """Return (agent_cli, session_id|None) for an agent process, else None.

    Distinguishes the user-facing agent process from its MCP servers, language
    servers, and our own launcher/tokensmash processes (which must never be
    swept).
    """
    if "tokensmash" in cmdline:
        return None
    # Exclude MCP/helper processes that merely contain the agent name.
    if "mcp-server" in cmdline or "mcp_server" in cmdline or "context-mode" in cmdline:
        return None
    # codex: the top-level `codex resume <id>` (skip the vendored inner binary
    # to avoid double-emitting; the node wrapper is the canonical process).
    if re.search(r"(^|/)codex\s+resume\b", cmdline) and "codex-linux" not in cmdline and "vendor" not in cmdline:
        m = _CODEX_ID.search(cmdline) or _UUID.search(cmdline)
        return ("codex", m.group(1) if m else None)
    # claude: a process whose argv invokes the `claude` binary. A session id is
    # present only when resumed (--resume/--session-id); a freshly launched
    # claude has no id and is reported as unresumable.
    if re.search(r"(^|/)claude(\s|$)", cmdline):
        m = _CLAUDE_ID.search(cmdline)
        return ("claude", m.group(1) if m else None)
    return None


def discover_live_sessions(proc_root: str = "/proc") -> list[dict]:
    """Enumerate live agent sessions from /proc. Returns one dict per session.

    dict: {pid, agent, session_id, cwd, cmdline}. Deduped by (agent,
    session_id) so the node wrapper and any re-exec of the same session count
    once. Returns [] on non-Linux (no /proc).
    """
    root = Path(proc_root)
    if not root.is_dir():
        return []
    found: dict[tuple, dict] = {}
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        cmdline = _read_proc_cmdline(entry)
        if not cmdline:
            continue
        classified = _classify(cmdline)
        if classified is None:
            continue
        agent, sid = classified
        cwd = _read_proc_cwd(entry)
        key = (agent, sid or entry.name)
        # Prefer the entry that has a session id and a readable cwd.
        existing = found.get(key)
        if existing and existing.get("session_id") and not sid:
            continue
        found[key] = {
            "pid": entry.name,
            "agent": agent,
            "session_id": sid,
            "cwd": cwd,
            "cmdline": cmdline,
        }
    return sorted(found.values(), key=lambda d: (d["agent"], d.get("session_id") or ""))


def relaunch_command(session: dict) -> str | None:
    """Emit the launcher command that resumes this session through the wrapper.

    None when the session id is unknown (cannot resume deterministically).
    """
    sid = session.get("session_id")
    if not sid:
        return None
    agent = session["agent"]
    if agent == "claude":
        return f"tokensmash launch claude -- --resume {sid}"
    if agent == "codex":
        return f"tokensmash launch codex -- resume {sid}"
    return None


def report(sessions: list[dict]) -> str:
    """Human-readable resweep plan (dry-run: commands the operator should run)."""
    if not sys.platform.startswith("linux"):
        return (
            "resweep: live-session discovery is implemented via /proc (Linux only).\n"
            "On this platform, relaunch agent sessions through `tokensmash launch` manually."
        )
    lines = ["=== Resweep plan (blanket — run ALL or none) ==="]
    if not sessions:
        lines.append("No live agent sessions found.")
        return "\n".join(lines)
    runnable = 0
    skipped = 0
    for s in sessions:
        cmd = relaunch_command(s)
        loc = s.get("cwd") or "?"
        if cmd:
            runnable += 1
            lines.append(f"  [{s['agent']}] {loc}")
            lines.append(f"    {cmd}")
        else:
            skipped += 1
            lines.append(f"  [{s['agent']}] {loc}  — no session id, cannot resume; relaunch manually")
    lines.append("")
    lines.append(f"{runnable} session(s) to relaunch, {skipped} without a resumable id.")
    lines.append(
        "Run the commands above to enroll these sessions (context is preserved by\n"
        "--resume). This is a BLANKET sweep: relaunch every line or none, never a\n"
        "hand-picked subset — selective relaunching self-selects the actuated\n"
        "sample and biases the estimate."
    )
    return "\n".join(lines)
