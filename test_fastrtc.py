import asyncio
from fastrtc import get_tts_model

async def main():
    print("Getting fastrtc tts model...")
    tts = get_tts_model()
    print("Got model. Streaming...")
    chunks = tts.stream_tts_sync("Hello world, this is a streaming real-time test!")
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i}: type={type(chunk)}")

asyncio.run(main())
