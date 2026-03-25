"""
server.py — FastAPI wrapper around Kiro CLI.

Two modes:
1. ACP (default model "auto") — full session support, multi-turn
2. Chat fallback (any model) — single-shot via `kiro-cli chat --model X --no-interactive`
"""

import asyncio
import logging
import os
import re
import subprocess
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from acp_client import ACPClient, PromptResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("kiro-api")

# ── Configuration ─────────────────────────────────────

KIRO_CLI_PATH = os.getenv("KIRO_CLI_PATH", "kiro-cli")
DEFAULT_CWD = os.getenv("KIRO_DEFAULT_CWD", "/tmp/kiro-workspace")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8642"))
DEFAULT_MODEL = "auto"  # ACP default

AVAILABLE_MODELS = [
    "auto",
    "claude-opus-4.6",
    "claude-sonnet-4.6",
    "claude-opus-4.5",
    "claude-sonnet-4.5",
    "claude-sonnet-4",
    "claude-haiku-4.5",
]

# ── State ─────────────────────────────────────────────

acp: Optional[ACPClient] = None
sessions: dict[str, dict] = {}


# ── Chat Fallback (for non-default models) ────────────

ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]|\x1b\].*?\x07|\x1b\[\?[0-9]*[a-zA-Z]')

SKIP_PATTERNS = [
    '⠀', '╭', '╰', '│',  # Banner box
    'Model:', 'Plan:',  # Status line
    'All tools are now trusted', 'Agents can sometimes', 'Learn more at',  # Trust warning
    'Did you know',  # Tips
    'Credits:', '▸',  # Footer
]

def _clean_chat_output(raw: str) -> str:
    """Strip ANSI codes and Kiro banner/chrome from chat --no-interactive output."""
    text = ANSI_RE.sub('', raw)
    lines = text.split('\n')

    content_lines = []
    found_prompt = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if found_prompt:
                content_lines.append('')
            continue

        # Skip known chrome
        if any(stripped.startswith(p) for p in SKIP_PATTERNS):
            continue

        # The "> " line is the response start marker
        if stripped.startswith('> '):
            found_prompt = True
            # The content after "> " is the first line of the response
            first_line = stripped[2:].strip()
            if first_line:
                content_lines.append(first_line)
            continue

        if found_prompt:
            content_lines.append(line.rstrip())

    # Trim trailing empty lines
    while content_lines and not content_lines[-1].strip():
        content_lines.pop()

    return '\n'.join(content_lines).strip()


async def chat_prompt(task: str, model: str, cwd: str, timeout: int = 300) -> PromptResult:
    """Execute a prompt via kiro-cli chat --model X --no-interactive."""
    cmd = [
        KIRO_CLI_PATH, "chat",
        "--model", model,
        "--no-interactive",
        "--trust-all-tools",
        task,
    ]

    start = time.time()
    try:
        proc = await asyncio.to_thread(
            subprocess.run,
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"Chat timed out after {timeout}s")

    elapsed = time.time() - start
    raw_output = proc.stdout + proc.stderr

    # Extract credits info
    credits = 0.0
    credits_match = re.search(r'Credits:\s*([\d.]+)', raw_output)
    if credits_match:
        credits = float(credits_match.group(1))

    text = _clean_chat_output(proc.stdout)

    result = PromptResult()
    result.text = text
    result.stop_reason = "end_turn"
    result.kiro_credits = credits
    return result


# ── Lifespan ──────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global acp
    os.makedirs(DEFAULT_CWD, exist_ok=True)
    acp = ACPClient(KIRO_CLI_PATH)
    log.info("Starting ACP client (default model)...")
    try:
        result = acp.start(cwd=DEFAULT_CWD)
        log.info("ACP handshake OK")
    except Exception as e:
        log.error("Failed to start ACP: %s", e)
        raise
    yield
    log.info("Shutting down...")
    acp.stop()


app = FastAPI(
    title="Kiro CLI API",
    description=(
        "REST API wrapper for Kiro CLI. Supports model selection.\n\n"
        "**Default model (auto)**: Full ACP mode with session support.\n\n"
        "**Other models**: Single-shot via `kiro-cli chat --model X`."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ── Pydantic Models ───────────────────────────────────

class SessionCreateRequest(BaseModel):
    cwd: str = Field(default=None, description="Working directory")
    model: str = Field(default=None, description="Only 'auto' supports sessions")


class SessionCreateResponse(BaseModel):
    session_id: str
    cwd: str
    model: str
    created_at: float


class PromptRequest(BaseModel):
    task: str = Field(..., description="The coding task")
    timeout: int = Field(default=300)


class PromptResponse(BaseModel):
    text: str
    model: str
    mode: str = Field(description="'acp' or 'chat'")
    tool_calls: list = []
    stop_reason: str = ""
    kiro_credits: float = 0.0
    elapsed_seconds: float = 0.0


class QuickPromptRequest(BaseModel):
    task: str = Field(..., description="The coding task")
    model: str = Field(default=None, description=f"Available: {', '.join(AVAILABLE_MODELS)}")
    cwd: str = Field(default=None, description="Working directory")
    timeout: int = Field(default=300)


class HealthResponse(BaseModel):
    status: str
    acp_running: bool
    active_sessions: int
    available_models: list
    default_model: str
    note: str


# ── Endpoints ─────────────────────────────────────────

@app.get("/", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if acp and acp.is_running() else "degraded",
        acp_running=acp.is_running() if acp else False,
        active_sessions=len(sessions),
        available_models=AVAILABLE_MODELS,
        default_model=DEFAULT_MODEL,
        note="Sessions only available for default model (auto). Other models use single-shot chat mode.",
    )


@app.get("/models")
async def list_models():
    """List available models."""
    return {
        "models": AVAILABLE_MODELS,
        "default": DEFAULT_MODEL,
        "note": "model='auto' uses ACP (sessions supported). Others use chat mode (single-shot).",
    }


@app.post("/prompt", response_model=PromptResponse)
async def quick_prompt(req: QuickPromptRequest):
    """
    Send a coding task. Supports model selection.

    - model='auto' (default): uses ACP, full session
    - Other models: uses kiro-cli chat --model X (single-shot)
    """
    model = req.model or DEFAULT_MODEL
    if model not in AVAILABLE_MODELS:
        raise HTTPException(400, f"Invalid model. Available: {', '.join(AVAILABLE_MODELS)}")

    cwd = req.cwd or DEFAULT_CWD
    os.makedirs(cwd, exist_ok=True)
    start = time.time()

    if model == DEFAULT_MODEL:
        # ACP mode
        if not acp or not acp.is_running():
            raise HTTPException(503, "ACP not running")
        try:
            session_id, _ = await asyncio.to_thread(acp.session_new, cwd)
            result = await asyncio.to_thread(
                acp.session_prompt, session_id, req.task, None, req.timeout
            )
        except TimeoutError:
            raise HTTPException(504, f"Timed out after {req.timeout}s")
        except Exception as e:
            raise HTTPException(500, f"ACP error: {e}")

        return PromptResponse(
            text=result.text,
            model=model,
            mode="acp",
            tool_calls=[asdict(tc) for tc in result.tool_calls],
            stop_reason=result.stop_reason,
            kiro_credits=result.kiro_credits,
            elapsed_seconds=round(time.time() - start, 2),
        )
    else:
        # Chat fallback mode
        try:
            result = await chat_prompt(req.task, model, cwd, req.timeout)
        except TimeoutError:
            raise HTTPException(504, f"Timed out after {req.timeout}s")
        except Exception as e:
            raise HTTPException(500, f"Chat error: {e}")

        return PromptResponse(
            text=result.text,
            model=model,
            mode="chat",
            tool_calls=[],
            stop_reason=result.stop_reason,
            kiro_credits=result.kiro_credits,
            elapsed_seconds=round(time.time() - start, 2),
        )


# ── Session endpoints (ACP default model only) ───────

@app.post("/sessions", response_model=SessionCreateResponse)
async def create_session(req: SessionCreateRequest = SessionCreateRequest()):
    """Create a session (default model only)."""
    model = req.model or DEFAULT_MODEL
    if model != DEFAULT_MODEL:
        raise HTTPException(400, f"Sessions only supported for model '{DEFAULT_MODEL}'. Use /prompt with model param for other models.")

    if not acp or not acp.is_running():
        raise HTTPException(503, "ACP not running")

    cwd = req.cwd or DEFAULT_CWD
    os.makedirs(cwd, exist_ok=True)

    try:
        session_id, _ = await asyncio.to_thread(acp.session_new, cwd)
    except Exception as e:
        raise HTTPException(500, f"Failed: {e}")

    sessions[session_id] = {
        "cwd": cwd, "model": model,
        "created_at": time.time(), "last_used": time.time(),
    }
    return SessionCreateResponse(
        session_id=session_id, cwd=cwd, model=model,
        created_at=sessions[session_id]["created_at"],
    )


@app.get("/sessions")
async def list_sessions():
    return {"sessions": sessions}


@app.post("/sessions/{session_id}/prompt", response_model=PromptResponse)
async def send_prompt(session_id: str, req: PromptRequest):
    """Send a prompt to an existing ACP session."""
    if session_id not in sessions:
        raise HTTPException(404, f"Session not found")
    if not acp or not acp.is_running():
        raise HTTPException(503, "ACP not running")

    sessions[session_id]["last_used"] = time.time()
    start = time.time()

    try:
        result = await asyncio.to_thread(
            acp.session_prompt, session_id, req.task, None, req.timeout
        )
    except TimeoutError:
        raise HTTPException(504, f"Timed out after {req.timeout}s")
    except Exception as e:
        raise HTTPException(500, f"Prompt failed: {e}")

    return PromptResponse(
        text=result.text,
        model=sessions[session_id]["model"],
        mode="acp",
        tool_calls=[asdict(tc) for tc in result.tool_calls],
        stop_reason=result.stop_reason,
        kiro_credits=result.kiro_credits,
        elapsed_seconds=round(time.time() - start, 2),
    )


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    if session_id in sessions:
        del sessions[session_id]
        return {"status": "deleted"}
    raise HTTPException(404, "Not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
