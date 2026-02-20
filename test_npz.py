import numpy as np
from pathlib import Path

path = Path.home() / ".jaraxxus" / "models" / "kitten-tts" / "voices.npz"
data = np.load(path)
print("Keys in voices.npz:", list(data.keys()))
