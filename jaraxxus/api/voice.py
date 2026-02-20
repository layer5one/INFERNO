"""Voice interface — TTS/STT with pluggable backends.

TTS: kitten-tts-mini-0.8 (loaded at boot if model files exist)
STT: stub (not implemented)

Design: Server returns WAV bytes. Client handles playback.
This sidesteps PulseAudio/PipeWire/ALSA configuration entirely.
"""
from __future__ import annotations
import logging
from pathlib import Path

_log = logging.getLogger(__name__)
_tts_model = None
_TTS_MODEL_PATH = Path.home() / ".jaraxxus" / "models" / "kitten-tts"


def init_tts(model_path: str | Path | None = None) -> bool:
    """Initialize TTS model. Returns True if successful."""
    global _tts_model
    path = Path(model_path) if model_path else _TTS_MODEL_PATH
    if not path.exists():
        _log.info("TTS model not found at %s — voice disabled", path)
        return False
    try:
        import onnxruntime as ort
        import json
        
        config_path = path / "config.json"
        with open(config_path, "r") as f:
            config = json.load(f)
            
        model_file = config.get("model_file", "kitten_tts_mini_v0_8.onnx")
        model_path = path / model_file
        
        _tts_model = {
            "session": ort.InferenceSession(str(model_path)),
            "config": config,
            "path": str(path),
        }
        _log.info("TTS model loaded from ONNX: %s", path)
        return True
    except Exception as e:
        _log.warning("TTS init failed: %s", e)
        _tts_model = None
        return False


async def stream_sentence_audio(sentence: str):
    """Generate audio via FastRTC Kokoro and return it as wav bytes."""
    try:
        from fastrtc import get_tts_model
        import soundfile as sf
        import io
        import numpy as np

        tts = get_tts_model()
        # accumulate generator chunks 
        audio_data = []
        sample_rate = 24000
        async for sr, chunk in tts.stream_tts(sentence):
            sample_rate = sr
            audio_data.append(chunk)

        if not audio_data:
            return None

        audio_array = np.concatenate(audio_data)
        wav_io = io.BytesIO()
        sf.write(wav_io, audio_array, samplerate=sample_rate, format="WAV")
        return wav_io.getvalue()
    except Exception as e:
        import traceback
        _log.error("Live TTS stream failed:\n%s", traceback.format_exc())
        return None
        
    except Exception as e:
        import traceback
        _log.error("TTS inference failed:\n%s", traceback.format_exc())
        return None


_stt_model = None

def init_stt() -> bool:
    """Initialize Faster-Whisper STT model."""
    global _stt_model
    try:
        from faster_whisper import WhisperModel
        # Load local base.en model on CPU (or GPU if configured)
        _stt_model = WhisperModel("base.en", device="cpu", compute_type="int8")
        _log.info("STT model loaded: faster-whisper base.en")
        return True
    except Exception as e:
        _log.warning("STT init failed: %s", e)
        return False

async def speech_to_text(audio: bytes) -> str:
    """Convert audio to text using faster-whisper."""
    if _stt_model is None:
        initialized = init_stt()
        if not initialized:
            raise NotImplementedError("STT backend failed to initialize")
            
    import tempfile
    import os
    
    try:
        # Write bytes to a temporary wav file for processing
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio)
            tmp_path = tmp.name
            
        if _stt_model is not None:
            segments, _ = _stt_model.transcribe(tmp_path, beam_size=5)
            text = " ".join([segment.text for segment in segments]).strip()
        else:
            text = ""
        
        os.remove(tmp_path)
        return text
    except Exception as e:
        _log.error("STT transcription failed: %s", e)
        return ""


def is_tts_available() -> bool:
    """Check if TTS model is loaded and ready."""
    return _tts_model is not None
