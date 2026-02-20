import asyncio
import pytest
import time
from unittest.mock import AsyncMock, MagicMock, patch


# ── Reasoner ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reasoner_returns_string_on_success():
    from jaraxxus.lifeline.reasoner import invoke_reasoner
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='<think>root cause analysis</think>{"root_cause": "path error", "new_approach": "use absolute paths"}'
    )
    result = await invoke_reasoner(
        task_description="read a file",
        failure_history=[{"error": "Permission denied", "tool": "read_file"}],
        llm=mock_llm,
    )
    assert isinstance(result, str) and len(result) > 0


@pytest.mark.asyncio
async def test_reasoner_returns_none_on_exception():
    from jaraxxus.lifeline.reasoner import invoke_reasoner
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = Exception("LLM offline")
    result = await invoke_reasoner("test", [], mock_llm)
    assert result is None


# ── Antigravity ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_antigravity_returns_output_on_success():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"Use try/except here", b""))
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        result = await invoke_antigravity("help me fix this")
    assert result == "Use try/except here"


@pytest.mark.asyncio
async def test_antigravity_returns_none_when_not_installed():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()):
        result = await invoke_antigravity("test prompt")
    assert result is None


@pytest.mark.asyncio
async def test_antigravity_returns_none_on_nonzero_exit():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    mock_proc = MagicMock()
    mock_proc.returncode = 1
    mock_proc.communicate = AsyncMock(return_value=(b"", b"error"))
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        result = await invoke_antigravity("test")
    assert result is None


# ── Narrator ─────────────────────────────────────────────────────────────────

def test_narrator_create_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, _pending
    token = create_authorization_token("test prompt")
    assert token in _pending
    assert _pending[token]["authorized"] is None
    assert _pending[token]["prompt"] == "test prompt"
    assert _pending[token]["expires_at"] > time.time()


def test_narrator_authorize_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, authorize_token, _pending
    token = create_authorization_token("test")
    authorize_token(token, authorized=True)
    assert _pending[token]["authorized"] is True


def test_narrator_deny_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, authorize_token, _pending
    token = create_authorization_token("test")
    authorize_token(token, authorized=False)
    assert _pending[token]["authorized"] is False


def test_narrator_expired_token():
    from jaraxxus.lifeline.narrator import create_authorization_token, is_token_expired
    token = create_authorization_token("test", expires_in=0)
    time.sleep(0.01)
    assert is_token_expired(token) is True


def test_narrator_valid_token_not_expired():
    from jaraxxus.lifeline.narrator import create_authorization_token, is_token_expired
    token = create_authorization_token("test", expires_in=600)
    assert is_token_expired(token) is False


@pytest.mark.asyncio
async def test_narrator_invoke_returns_output():
    from jaraxxus.lifeline.narrator import invoke_narrator
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.communicate = AsyncMock(return_value=(b"Here is the solution", b""))
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        result = await invoke_narrator("fix this bug")
    assert result == "Here is the solution"


@pytest.mark.asyncio
async def test_narrator_returns_none_when_not_installed():
    from jaraxxus.lifeline.narrator import invoke_narrator
    with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError()):
        result = await invoke_narrator("test")
    assert result is None


@pytest.mark.asyncio
async def test_antigravity_returns_none_on_timeout_and_reaps_process():
    from jaraxxus.lifeline.antigravity import invoke_antigravity
    mock_proc = MagicMock()
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock()
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
         patch("asyncio.wait_for", side_effect=asyncio.TimeoutError):
        result = await invoke_antigravity("test")
    assert result is None
    mock_proc.kill.assert_called_once()
    mock_proc.wait.assert_called_once()


@pytest.mark.asyncio
async def test_narrator_returns_none_on_timeout_and_reaps_process():
    from jaraxxus.lifeline.narrator import invoke_narrator
    mock_proc = MagicMock()
    mock_proc.kill = MagicMock()
    mock_proc.wait = AsyncMock()
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc), \
         patch("asyncio.wait_for", side_effect=asyncio.TimeoutError):
        result = await invoke_narrator("test")
    assert result is None
    mock_proc.kill.assert_called_once()
    mock_proc.wait.assert_called_once()


@pytest.mark.asyncio
async def test_wait_for_authorization_returns_true_when_authorized():
    from jaraxxus.lifeline.narrator import create_authorization_token, authorize_token, wait_for_authorization
    token = create_authorization_token("test", expires_in=60)
    authorize_token(token, authorized=True)
    result = await wait_for_authorization(token, poll_interval=0.001)
    assert result is True


@pytest.mark.asyncio
async def test_wait_for_authorization_returns_none_when_expired():
    from jaraxxus.lifeline.narrator import create_authorization_token, wait_for_authorization
    token = create_authorization_token("test", expires_in=0)
    await asyncio.sleep(0.01)
    result = await wait_for_authorization(token, poll_interval=0.001)
    assert result is None
