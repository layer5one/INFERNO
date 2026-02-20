import asyncio
from fastrtc import get_tts_model

async def main():
    print("Getting fastrtc tts model...")
    tts = get_tts_model()
    print("Got model. Streaming text...")
    chunks = tts.stream_tts_sync("Hello world, this is a streaming real-time test!")
    for i, chunk in enumerate(chunks):
        sr, data = chunk
        print(f"Chunk {i}: format={type(data)}, shape={data.shape}, sr={sr}")

asyncio.run(main())
