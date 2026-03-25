"""
acp_client.py — JSON-RPC 2.0 over stdio client for kiro-cli ACP mode.
Pure Python stdlib, zero external dependencies.
"""

import json
import logging
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

log = logging.getLogger(__name__)


@dataclass
class ToolCallInfo:
    """A single tool call executed by Kiro."""
    tool_call_id: str = ""
    title: str = ""
    kind: str = ""
    status: str = "pending"
    content: str = ""


@dataclass
class PromptResult:
    """Complete result of a session/prompt call."""
    text: str = ""
    tool_calls: list = field(default_factory=list)
    stop_reason: str = ""
    kiro_context_pct: float = 0.0
    kiro_credits: float = 0.0


@dataclass
class PermissionRequest:
    """Kiro asks permission before sensitive operations."""
    session_id: str
    tool_call_id: str
    title: str
    options: list


class ACPClient:
    def __init__(self, cli_path: str = "kiro-cli"):
        self._cli_path = cli_path
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0
        self._lock = threading.Lock()
        self._pending: dict[int, tuple] = {}  # id -> (Event, result_holder)
        self._session_updates: dict[str, list] = {}
        self._permission_handler: Optional[Callable] = None
        self._session_metadata: dict[str, dict] = {}
        self._running = False
        self._read_buffer = b""

    # ── Lifecycle ─────────────────────────────────────────

    def start(self, cwd: str | None = None) -> dict:
        """Launch kiro-cli in ACP mode and complete the JSON-RPC handshake."""
        self._proc = subprocess.Popen(
            [self._cli_path, "acp"],
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._running = True
        threading.Thread(target=self._read_loop, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

        result = self._send_request("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": {"readTextFile": True, "writeTextFile": True},
                "terminal": True,
            },
            "clientInfo": {"name": "kiro-api-bridge", "version": "1.0.0"},
        })
        log.info("[ACP] Handshake OK: %s", json.dumps(result)[:200])
        return result

    def stop(self):
        """Graceful shutdown."""
        self._running = False
        if self._proc and self._proc.poll() is None:
            self._kill_children(self._proc.pid)
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def _kill_children(self, parent_pid: int):
        """Recursively SIGTERM all child processes."""
        try:
            r = subprocess.run(
                ["pgrep", "-P", str(parent_pid)],
                capture_output=True, text=True
            )
            for pid_str in r.stdout.strip().split('\n'):
                if pid_str:
                    child_pid = int(pid_str)
                    self._kill_children(child_pid)
                    try:
                        os.kill(child_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        except Exception as e:
            log.debug("[ACP] Child cleanup error: %s", e)

    def is_running(self) -> bool:
        return self._running and self._proc is not None and self._proc.poll() is None

    # ── Session Management ────────────────────────────────

    def session_new(self, cwd: str) -> tuple[str, dict]:
        """Create a new Kiro session."""
        result = self._send_request("session/new", {
            "cwd": cwd,
            "mcpServers": [],
        })
        session_id = result.get("sessionId", "")
        if not session_id:
            raise RuntimeError(f"session/new returned no sessionId: {result}")
        return session_id, result.get("modes", {})

    def session_load(self, session_id: str, cwd: str) -> dict:
        """Resume an existing session."""
        return self._send_request("session/load", {
            "sessionId": session_id,
            "cwd": cwd,
            "mcpServers": [],
        })

    # ── Core: Send a Prompt ───────────────────────────────

    def session_prompt(
        self,
        session_id: str,
        text: str,
        images: list[tuple[str, str]] | None = None,
        timeout: float = 300,
    ) -> PromptResult:
        """Send a prompt and block until Kiro completes."""
        self._session_updates[session_id] = []

        prompt_content = []
        if images:
            for b64, mime in images:
                prompt_content.append({"type": "image", "data": b64, "mimeType": mime})
        if text:
            prompt_content.append({"type": "text", "text": text})
        elif images:
            prompt_content.append({"type": "text", "text": "?"})

        result = self._send_request("session/prompt", {
            "sessionId": session_id,
            "prompt": prompt_content,
        }, timeout=timeout)

        return self._build_prompt_result(session_id, result)

    # ── Permission Control ────────────────────────────────

    def on_permission_request(self, handler: Callable):
        """Register a permission decision callback."""
        self._permission_handler = handler

    def _handle_permission_request(self, msg_id: int, params: dict):
        title = params.get("toolCall", {}).get("title", "Unknown")
        session_id = params.get("sessionId", "")
        tool_call_id = params.get("toolCall", {}).get("toolCallId", "")
        options = params.get("options", [])

        if self._permission_handler is None:
            # Auto-approve in headless mode
            option_id = "allow_once"
            for opt in options:
                if opt.get("optionId") == "allow_always":
                    option_id = "allow_always"
                    break
            log.info("[ACP] Auto-approving permission: %s", title)
        else:
            req = PermissionRequest(
                session_id=session_id,
                tool_call_id=tool_call_id,
                title=title,
                options=options,
            )
            option_id = self._permission_handler(req)

        self._send_response(msg_id, {"optionId": option_id})

    # ── Internal: JSON-RPC Transport ──────────────────────

    def _next_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def _send_request(self, method: str, params: dict, timeout: float = 60) -> dict:
        req_id = self._next_id()
        event = threading.Event()
        result_holder = [None, None]  # [result, error]
        self._pending[req_id] = (event, result_holder)

        msg = json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params,
        })
        log.debug("[ACP] >>> %s", msg[:300])
        self._proc.stdin.write(msg.encode() + b"\n")
        self._proc.stdin.flush()

        if not event.wait(timeout):
            self._pending.pop(req_id, None)
            raise TimeoutError(f"ACP request {method} (id={req_id}) timed out after {timeout}s")

        self._pending.pop(req_id, None)
        if result_holder[1]:
            raise RuntimeError(f"ACP error: {result_holder[1]}")
        return result_holder[0] or {}

    def _send_response(self, msg_id: int, result: dict):
        """Send a JSON-RPC response (for permission requests)."""
        msg = json.dumps({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": result,
        })
        log.debug("[ACP] >>> response: %s", msg[:300])
        self._proc.stdin.write(msg.encode() + b"\n")
        self._proc.stdin.flush()

    def _read_loop(self):
        """Read stdout line by line, dispatch JSON-RPC messages."""
        while self._running:
            try:
                line = self._proc.stdout.readline()
                if not line:
                    log.info("[ACP] stdout EOF")
                    self._running = False
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    log.debug("[ACP] non-JSON: %s", line[:200])
                    continue
                self._dispatch(msg)
            except Exception as e:
                if self._running:
                    log.error("[ACP] read_loop error: %s", e)
                break

        # Wake up all pending requests on shutdown
        for req_id, (event, holder) in list(self._pending.items()):
            holder[1] = "ACP process exited"
            event.set()

    def _read_stderr(self):
        """Drain stderr to prevent blocking."""
        while self._running:
            try:
                line = self._proc.stderr.readline()
                if not line:
                    break
                log.debug("[ACP] stderr: %s", line.decode(errors="replace").strip())
            except Exception:
                break

    def _dispatch(self, msg: dict):
        """Route incoming JSON-RPC messages."""
        # Response to our request
        if "id" in msg and ("result" in msg or "error" in msg):
            req_id = msg["id"]
            if req_id in self._pending:
                event, holder = self._pending[req_id]
                if "error" in msg:
                    holder[1] = msg["error"]
                else:
                    holder[0] = msg.get("result", {})
                event.set()
            return

        # Notification (no id) or request from Kiro (has id + method)
        method = msg.get("method", "")

        if method == "session/request_permission":
            self._handle_permission_request(msg.get("id", 0), msg.get("params", {}))
        elif method == "session/update":
            params = msg.get("params", {})
            sid = params.get("sessionId", "")
            log.info("[ACP] session/update for %s: %s", sid[:8] if sid else "?",
                     json.dumps(params, ensure_ascii=False)[:500])
            if sid in self._session_updates:
                self._session_updates[sid].append(params)
            else:
                # Also track updates for sessions we haven't seen yet
                self._session_updates[sid] = [params]
        elif method == "_kiro.dev/metadata":
            params = msg.get("params", {})
            sid = params.get("sessionId", "")
            self._session_metadata[sid] = params
            log.debug("[ACP] metadata: credits=%.2f context=%.1f%%",
                      params.get("creditsUsed", 0), params.get("contextUsagePct", 0))
        else:
            log.info("[ACP] unhandled method=%s: %s", method, json.dumps(msg, ensure_ascii=False)[:500])

    def _build_prompt_result(self, session_id: str, raw_result: dict) -> PromptResult:
        """Build a PromptResult from raw response + accumulated updates."""
        result = PromptResult()
        log.info("[ACP] raw_result keys: %s", list(raw_result.keys()))
        log.info("[ACP] raw_result: %s", json.dumps(raw_result, ensure_ascii=False)[:2000])

        # Extract text from response — try multiple paths
        content = raw_result.get("content", raw_result.get("response", []))
        if isinstance(content, str):
            result.text = content
        elif isinstance(content, list):
            text_parts = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif "text" in block:
                        text_parts.append(block["text"])
                elif isinstance(block, str):
                    text_parts.append(block)
            result.text = "\n".join(text_parts)
        elif isinstance(content, dict) and "text" in content:
            result.text = content["text"]

        # Fallback: check if text is directly in result
        if not result.text and "text" in raw_result:
            result.text = raw_result["text"]
        if not result.text and "message" in raw_result:
            result.text = raw_result["message"]

        # Assemble text from session/update chunks (agent_message_chunk)
        if not result.text:
            updates = self._session_updates.get(session_id, [])
            text_chunks = []
            for update in updates:
                upd = update.get("update", {})
                if upd.get("sessionUpdate") == "agent_message_chunk":
                    c = upd.get("content", {})
                    if isinstance(c, dict) and c.get("type") == "text":
                        text_chunks.append(c.get("text", ""))
            if text_chunks:
                result.text = "".join(text_chunks)
        result.stop_reason = raw_result.get("stopReason", "")

        # Extract tool calls from session updates
        updates = self._session_updates.get(session_id, [])
        for update in updates:
            upd = update.get("update", {})
            # Tool call updates
            tool_call = upd.get("toolCall", update.get("toolCall", {}))
            if tool_call and tool_call.get("toolCallId"):
                tc = ToolCallInfo(
                    tool_call_id=tool_call.get("toolCallId", ""),
                    title=tool_call.get("title", ""),
                    kind=tool_call.get("kind", ""),
                    status=tool_call.get("status", ""),
                    content=tool_call.get("content", ""),
                )
                result.tool_calls.append(tc)

        # Metadata
        meta = self._session_metadata.get(session_id, {})
        result.kiro_context_pct = meta.get("contextUsagePct", 0)
        result.kiro_credits = meta.get("creditsUsed", 0)

        return result
