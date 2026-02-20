"""Tests for the voice interface."""
import pytest
from unittest.mock import MagicMock, patch


@pytest.mark.asyncio
async def test_text_to_speech_returns_bytes_when_model_loaded():
    from jaraxxus.api.voice import text_to_speech
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {"input_ids": MagicMock()}
    import numpy as np
    mock_output = MagicMock()
    mock_output.numpy.return_value = np.zeros(100, dtype=np.float32)
    mock_model.generate.return_value = [mock_output]
    mock_torch = MagicMock()
    with patch("jaraxxus.api.voice._tts_model", {"tokenizer": mock_tokenizer, "model": mock_model, "path": "/tmp"}), \
         patch.dict("sys.modules", {"torch": mock_torch}):
        audio = await text_to_speech("Hello world")
    assert isinstance(audio, bytes)
    assert len(audio) > 0


@pytest.mark.asyncio
async def test_text_to_speech_returns_none_when_no_model():
    from jaraxxus.api.voice import text_to_speech
    with patch("jaraxxus.api.voice._tts_model", None):
        audio = await text_to_speech("Hello")
    assert audio is None


@pytest.mark.asyncio
async def test_speech_to_text_raises_not_implemented():
    from jaraxxus.api.voice import speech_to_text
    with pytest.raises(NotImplementedError):
        await speech_to_text(b"audio data")


def test_is_tts_available_false_by_default():
    from jaraxxus.api.voice import is_tts_available
    with patch("jaraxxus.api.voice._tts_model", None):
        assert is_tts_available() is False


def test_is_tts_available_true_when_loaded():
    from jaraxxus.api.voice import is_tts_available
    with patch("jaraxxus.api.voice._tts_model", {"model": "x"}):
        assert is_tts_available() is True
