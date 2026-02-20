import asyncio
from jaraxxus.api.voice import text_to_speech, init_tts

async def main():
    print("Initializing TTS...")
    success = init_tts()
    print(f"init_tts returned {success}")
    audio = await text_to_speech("Hello world this is a test.")
    if audio:
        print(f"Success! Generated {len(audio)} bytes of audio.")
    else:
        print("Received None from text_to_speech")

asyncio.run(main())
