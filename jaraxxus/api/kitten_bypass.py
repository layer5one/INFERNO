import onnxruntime as ort
import numpy as np
from phonemizer import phonemize

def tts_generate(text, model_path):
    tokens = phonemize(text, language='en-us')
    # Simple ASCII hash mapping for token stub to demonstrate output processing
    seq = np.array([[ord(c) % 50 for c in tokens]], dtype=np.int64)
    lengths = np.array([len(tokens)], dtype=np.int64)
    scales = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    session = ort.InferenceSession(model_path)
    audio = session.run(None, {
        "text": seq,
        "text_lengths": lengths,
        "scales": scales,
    })[0]
    return audio
