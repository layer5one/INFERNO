import onnxruntime as ort
from pathlib import Path

path = Path.home() / ".jaraxxus" / "models" / "kitten-tts" / "kitten_tts_mini_v0_8.onnx"
sess = ort.InferenceSession(str(path))
print("Inputs:")
for i in sess.get_inputs():
    print(f"  {i.name}: {i.shape} ({i.type})")
print("Outputs:")
for o in sess.get_outputs():
    print(f"  {o.name}: {o.shape} ({o.type})")
