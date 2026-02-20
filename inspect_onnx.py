import onnx
model = onnx.load("/home/taylo/.jaraxxus/models/kitten-tts/kitten_tts_mini_v0_8.onnx")
for i in model.graph.input:
    print(f"Input: {i.name}, Type: {i.type}")
for i in model.graph.output:
    print(f"Output: {i.name}, Type: {i.type}")
