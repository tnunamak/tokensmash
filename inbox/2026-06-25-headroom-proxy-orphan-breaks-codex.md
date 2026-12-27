# Headroom proxy orphaned by a live-test run silently breaks plain `codex`

**Date:** 2026-06-25
**Severity:** medium (breaks Codex entirely until noticed; non-obvious root cause)
**Surfaced via:** Codex failing to connect; user suspected the `:8787` URL was "headroom MCP"

## Symptom

Plain `codex` (not wrapped) failed on every request:

```
⚠ Falling back from WebSockets to HTTPS transport.
  stream disconnected before completion: Connection refused (os error 111)
■ stream disconnected before completion: error sending request for url
  (http://127.0.0.1:8787/v1/responses)
```

## Root cause

`headroom wrap codex` does **two separate things**, with mismatched lifetimes:

1. **Persistent:** edits `~/.codex/config.toml`, injecting a `model_provider = "headroom"`
   block + `[model_providers.headroom]` pointing Codex at `http://127.0.0.1:8787/v1`.
   This edit lives forever until `headroom unwrap codex`.
2. **Ephemeral:** starts the headroom proxy as a **child of the wrap invocation**. When the
   wrapping process tree ends, the proxy is meant to go with it.

There is **no systemd unit, no user autostart, no login hook** for the proxy (verified:
`systemctl --user` has no headroom unit; `~/.config/systemd/user/` has none). So once a
tokensmash live-test that used `headroom wrap codex` ends, the config edit persists but
nothing keeps the proxy alive.

In this incident the orphaned proxy actually outlived its wrap run and kept serving until
**07:38** today, when it hit a transient upstream DNS failure and exited without recovering:

```
httpx.ConnectError: [Errno -3] Temporary failure in name resolution
```

It left a stale `~/.headroom/.beacon_lock_8787` pointing at dead PID 192278. The next plain
`codex` session read the still-present config, dialed the dead port → `Connection refused`.
The WebSocket→HTTPS "fallback" in the error is just Codex degrading transport before
re-hitting the same dead port.

**Note for clarity:** `:8787` is the headroom **optimization proxy**, NOT the headroom MCP
server. Headroom is wired into Codex two independent ways — `[mcp_servers.headroom]` (stdio
MCP, fine) and `[model_providers.headroom]` (the `:8787` HTTP proxy, the thing that died).
Easy to conflate.

## Secondary finding: leaked `headroom mcp serve` processes

Found **47** orphaned `headroom mcp serve` stdio processes from prior Codex/Claude sessions
that never got reaped (PIDs 63691 … 306524). Unrelated to the connection error but holding
RAM — notable on this box where `/tmp` is RAM-backed. Reaped with
`pkill -f "headroom mcp serve"` (caveat: that pattern also matches the issuing shell's own
argv → self-SIGTERM, exit 144; the kill still lands on the real targets).

## Resolution applied

- Cleared stale `~/.headroom/.beacon_lock_8787`.
- Reaped the 47 leaked MCP procs.
- Restarted the proxy detached: `cd ~ && setsid headroom proxy >> ~/.headroom/logs/proxy.log 2>&1 < /dev/null &`
- Verified: `127.0.0.1:8787` listening (pid 341937); `/v1/models` returns 200 and fetches the
  Codex model registry from upstream; a live `codex-tui/0.142.2` request hit it cleanly.

## Implications for tokensmash

The live-test harness leaves a **standing fragility** on the host: any tokensmash case that
invokes `headroom wrap codex` mutates the user's global `~/.codex/config.toml` and depends on
a proxy that nothing keeps alive. After the run ends, plain `codex` is broken (silently, until
the next session) the moment that proxy dies — crash, reboot, DNS blip, OOM.

Recommendations to consider for the harness:

1. **Isolate the wrap to the run.** Don't let a live-test mutate the user's *global* Codex
   config. Use a run-scoped `CODEX_HOME`/config so the `model_provider = "headroom"` block
   never leaks past the experiment, and tear it down on exit (incl. crash paths — trap/finally).
2. **Own the proxy lifecycle explicitly.** Start the proxy as a tracked child, health-check
   `:8787` before launching cases, and kill + clear `.beacon_lock_8787` in teardown. Don't
   rely on `headroom wrap`'s implicit child lifetime.
3. **Detect orphans.** A preflight that warns if `~/.codex/config.toml` already contains a
   headroom `model_provider` block but nothing is listening on the configured port would have
   turned this 20-minute diagnosis into a one-line message.
4. **Reap MCP leaks.** If the harness spawns `headroom mcp serve` per case, ensure they're
   reaped on teardown.

## For the host (separate from tokensmash)

The user must decide between:
- **Managed proxy:** `systemd --user` unit, `Restart=on-failure`, auto-start at login — keeps
  headroom optimization always-on and self-healing.
- **Unwrap-by-default:** `headroom unwrap codex`, and only `headroom wrap codex` per experiment.

Leaning unwrap-by-default since the proxy is really a tokensmash experiment harness, not
something wanted in the hot path of every Codex session. (Decision pending.)
