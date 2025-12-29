from flask import Flask, request, jsonify,render_template
import os
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from rag.llm_agent import RAGAgent
from utils.transcribe import transcribe_audio, start_mic
import threading
from flask_socketio import SocketIO, emit



load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fraud-guard-secret!'
socketio = SocketIO(app)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize vector store and agent (in-memory for now)
agent = RAGAgent()


@app.route("/")
def index():
    return render_template('index.html')

@app.route("/analyze", methods=["POST"])
def analyze_file():
    """Handles manual file uploads for fraud analysis."""
    if 'audio' not in request.files:
        return jsonify({"error": "Missing audio file"}), 400
    
    file_obj = request.files['audio']
    filename = secure_filename(file_obj.filename or "upload.wav")
    file_path = os.path.join(UPLOAD_DIR, filename)
    file_obj.save(file_path)

    # Convert speech to text
    transcript = transcribe_audio(file_path)
    # Get fraud verdict from Gemini
    result = agent.analyze_audio(transcript)
    
    return jsonify({
        "transcript": transcript,
        "analysis": result
    })

def mic_callback(text, analysis):
    """
    This function is called by the transcription loop.
    It emits the live results to the frontend via WebSockets.
    """
    socketio.emit('new_analysis', {
        'text': text,
        'analysis': analysis
    })

def run_mic():
    """Wrapper to start the background mic listener."""
    # We pass a modified version of the start function that accepts the callback
    start_mic(agent, callback=mic_callback)

if __name__ == "__main__":
    # 1. Start Mic Monitor in a background thread
    # This prevents the mic loop from blocking the Flask server
    mic_thread = threading.Thread(target=run_mic, daemon=True)
    mic_thread.start()

    # 2. Start the SocketIO Web Server
    print(">>> Fraud Guard Dashboard running on http://localhost:8000")
    socketio.run(app, host="0.0.0.0", port=8000, debug=False, use_reloader=False)

