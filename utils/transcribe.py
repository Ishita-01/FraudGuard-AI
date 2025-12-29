# import os
# from faster_whisper import WhisperModel
# from dotenv import load_dotenv

# load_dotenv()

# # Initialize the model once globally for better performance
# # Use "base" or "small" for a good balance of speed and accuracy
# # Set device="cuda" if you have a GPU, otherwise use "cpu"
# model_size = "base"
# model = WhisperModel(model_size, device="cpu", compute_type="int8")

# def transcribe_audio(path: str) -> str:
#     """Transcribe audio file locally using Faster-Whisper."""
#     try:
#         # beam_size=5 is the default for better accuracy
#         segments, info = model.transcribe(path, beam_size=5)
        
#         # segments is a generator; we join the text from each part
#         transcript = " ".join([segment.text for segment in segments])
        
#         return transcript.strip()
#     except Exception as e:
#         print(f"[transcribe_audio] Error: {e}")
#         return ""





# import os
# from RealtimeSTT import AudioToTextRecorder
# from dotenv import load_dotenv

# load_dotenv()

# def transcribe_audio(path: str) -> str:
#     """
#     Transcribe audio file using RealtimeSTT.
#     Note: RealtimeSTT is optimized for live mic input; for files, 
#     we feed chunks manually.
#     """
#     try:
#         # Initialize recorder without microphone for file processing
#         # Use a small model like 'base' for speed
#         recorder = AudioToTextRecorder(
#             model="base",
#             use_microphone=False,
#             device="cpu", # Change to "cuda" if you have a GPU
#             compute_type="int8"
#         )

#         # RealtimeSTT expects raw 16-bit PCM at 16000Hz.
#         # For simplicity, if your files are already in that format:
#         with open(path, "rb") as f:
#             audio_chunk = f.read()
#             recorder.feed_audio(audio_chunk)

#         # Extract the transcribed text
#         transcript = recorder.text()
        
#         # Always shutdown to prevent memory leaks
#         recorder.shutdown()
        
#         return transcript.strip()
#     except Exception as e:
#         print(f"[RealtimeSTT] Error: {e}")
#         return ""




# import os
# import time
# from RealtimeSTT import AudioToTextRecorder

# # This variable will store the current active agent to handle callbacks
# active_agent = None

# def process_text_callback(text):
#     """
#     Callback function triggered every time a full sentence is finalized.
#     """
#     global active_agent
#     if not text or not active_agent:
#         return
        
#     print(f"\n[STT Output]: {text}")
    
#     # 1. Ingest into vector store for context
#     active_agent.ingest_texts([text])
    
#     # 2. Perform immediate fraud analysis on the new sentence
#     analysis = active_agent.analyze_audio(text)
#     print(f"[Fraud Analysis]: {analysis}")

# def start_realtime_transcription(agent_instance):
#     """
#     Starts a persistent, non-blocking microphone recorder.
#     """
#     global active_agent
#     active_agent = agent_instance

#     # Optimized for CPU usage (base model + int8)
#     recorder_config = {
#         'model': 'base.en', 
#         'use_microphone': True,
#         'compute_type': 'int8',
#         'on_recorded_chunk': None,
#         'enable_realtime_transcription': True, # Live preview
#         'spinner': True
#     }

#     recorder = AudioToTextRecorder(**recorder_config)
    
#     print("Wait until it says 'Speak now'...")
#     try:
#         while True:
#             # This loop runs indefinitely, triggering process_text_callback 
#             # whenever a sentence is completed.
#             recorder.text(process_text_callback)
#     except KeyboardInterrupt:
#         recorder.shutdown()

# def transcribe_audio_file(path: str, agent_instance=None):
#     """
#     Maintains compatibility with your existing /analyze endpoint for file uploads.
#     """
#     recorder = AudioToTextRecorder(use_microphone=False, model="base", compute_type="int8")
#     CHUNK_SIZE = 4096 
    
#     full_transcript = []
#     try:
#         with open(path, "rb") as f:
#             while True:
#                 chunk = f.read(CHUNK_SIZE)
#                 if not chunk: break
#                 recorder.feed_audio(chunk)
#                 time.sleep(0.01) # Faster than real-time for file processing
        
#         text = recorder.text().strip()
#         if agent_instance:
#             agent_instance.ingest_texts([text])
#         return text
#     finally:
#         recorder.shutdown()




import os
import time
import threading
from RealtimeSTT import AudioToTextRecorder

# This will hold our RAG agent so the callback can access it
# agent_instance = None
# recorder = None

# def speech_finalized_callback(text):
#     """Called every time a full sentence is detected."""
#     global agent_instance
#     if text and agent_instance:
#         print(f"\n[Detected Speech]: {text}")
#         # Send to your LLM for fraud detection
#         analysis = agent_instance.analyze_audio(text)
#         print(f"[Fraud Analysis]: {analysis}")

# def start_mic_recording(agent):
#     """Starts the persistent microphone listener in a loop."""
#     global agent_instance, recorder
#     agent_instance = agent
    
#     print("Initializing Microphone...")
#     recorder = AudioToTextRecorder(
#         model="base.en",
#         use_microphone=True,
#         compute_type="int8", # Faster on CPU
#         on_realtime_transcription_update=None, # Set to a function if you want character-by-character updates
#     )
    
#     print(">>> SPEAK NOW - System is listening for fraud...")
#     while True:
#         # recorder.text() blocks until speech is finished, then triggers callback
#         recorder.text(speech_finalized_callback)


def start_mic(agent, interval_seconds=1.0,callback=None):
    """
    Microphone listener using TIME-BASED chunking.
    Triggers the LLM every 'interval_seconds' regardless of sentence completion.
    """
    recorder_config = {
        'model': 'base.en',
        'use_microphone': True,
        'compute_type': 'int8',
        'enable_realtime_transcription': True,
        'realtime_processing_pause': 0.1,
        # We set these high so the library doesn't trigger its own sentence logic
        'post_speech_silence_duration': 10.0, 
        'min_length_of_recording': 0.1
    }

    recorder = AudioToTextRecorder(**recorder_config)
    print(f">>> Listening...")
    
    try:
        while True:
            # Start a timer for the specific chunk duration
            start_time = time.time()
            
            # While the interval hasn't passed, the recorder handles audio in the background
            while time.time() - start_time < interval_seconds:
                time.sleep(0.1)
            
            # Force the recorder to finalize the current text accumulated in this time slice
            text = recorder.text().strip()
            
            if text:
                print(f"[Time Chunk]: {text}")
                # Send the time-based chunk to your LLM for analysis
                #analysis = agent.analyze_audio(text)
                #print(f"[Fraud Analysis]: {analysis}")
                if callback:
                    analysis = agent.analyze_audio(text)
                    callback(text, analysis)
                
    except KeyboardInterrupt:
        recorder.shutdown()

def transcribe_audio(path: str) -> str:
    """Standard file-based transcription for your Postman /analyze endpoint."""
    # We use a separate local instance for files to avoid mic conflicts
    file_recorder = AudioToTextRecorder(use_microphone=False, model="base", compute_type="int8")
    CHUNK_SIZE = 4096 
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(CHUNK_SIZE)
                if not chunk: break
                file_recorder.feed_audio(chunk)
                time.sleep(0.01) 
        return file_recorder.text().strip()
    finally:
        file_recorder.shutdown()