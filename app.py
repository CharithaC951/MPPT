import os
import requests
import re
import time
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS
from pickupNickel import analyze_flexibility_from_video # Import the analysis function

# --- Utility Functions (Related to the Web Service/I/O) ---

def download_video(video_url, recording_id):
    """Downloads the video from the given URL and saves it to the temporary directory."""
    # Use /tmp for writable storage in Cloud Run
    local_filename = f"/tmp/{recording_id}_{int(time.time())}.mp4" 
    print(f"Downloading video from {video_url} to {local_filename}")
    try:
        response = requests.get(video_url, stream=True, timeout=120) 
        response.raise_for_status() 

        with open(local_filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
        return local_filename
    except Exception as e:
        print(f"Error downloading video: {e}")
        return None

# --- Task Routing ---

def run_analysis_for_task(task_id, video_path):
    """Routes the request to the correct analysis function."""
    
    # NOTE: Only Task ID 1 is currently implemented.
    try:
        task_id = int(task_id)
    except ValueError:
        return {"task_status": "FAILED", "error": f"Invalid task ID format: {task_id}"}


    if task_id == 1:
        return {"task_status": "PENDING", "error": "Task 1 (Lift a book and put on shelf) analysis not yet implemented."}
    elif task_id == 2:
        return {"task_status": "PENDING", "error": "Task 2 (Put On Jacket) analysis not yet implemented."}
    elif task_id == 3:
        analyze_flexibility_from_video(video_path)
    elif task_id == 4:
        return {"task_status": "PENDING", "error": "Task 4 (50-Foot Walk) analysis not yet implemented."}
    elif task_id == 5:
        return {"task_status": "PENDING", "error": "Task 5 (Climb 1 Flight) analysis not yet implemented."}
    elif task_id == 6:
        return {"task_status": "PENDING", "error": "Task 6 (Chair Rise 5x) analysis not yet implemented."}
    elif task_id == 7:
        return {"task_status": "PENDING", "error": "Task 7 (Climb 4 Flights) analysis not yet implemented."}
    elif task_id == 8:
        return {"task_status": "PENDING", "error": "Task 8 (Turn 360) analysis not yet implemented."}
    elif task_id == 9:
        return {"task_status": "PENDING", "error": "Task 9 (Standing Balance) analysis not yet implemented."}

    else:
        return {"task_status": "FAILED", "error": f"Unknown task ID: {task_id}"}


# --- Flask App Setup ---

app = Flask(__name__)

# Allow requests from localhost and your Netlify app
allowed_origins = [
    re.compile(r'http://localhost:\d+'),
    "https://automovementexam.netlify.app"
]

CORS(app,
     origins=allowed_origins,
     supports_credentials=True,
     allow_headers=["Content-Type", "Authorization"],
     methods=["POST", "OPTIONS"])


@app.route('/analyze', methods=['POST'])
def analyze_single_recording():
    """API endpoint to receive video URL and initiate analysis."""
    local_file_path = None
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data received"}), 400

        task_id = data.get('task_id')
        video_url = data.get('recording_url')
        recording_id = data.get('recording_id')

        if not all([task_id, video_url, recording_id]):
            return jsonify({"error": "Missing required fields: 'task_id', 'recording_url', or 'recording_id'"}), 400

        # 1. Download Video
        local_file_path = download_video(video_url, recording_id)

        if not local_file_path:
            return jsonify({"task_status": "FAILED", "error": "Failed to download video from the provided URL."}), 500

        # 2. Run Analysis (This is where task_id routes to the correct function)
        result = run_analysis_for_task(task_id, local_file_path)

        # 3. Return Results (The resulting JSON structure)
        return jsonify({
            "recording_id": recording_id,
            "task_id": task_id,
            "metrics": result
        })
    
    except Exception as e:
        print("🔥 Internal Exception occurred:", traceback.format_exc())
        return jsonify({"task_status": "FAILED", "error": "Internal server error", "details": str(e)}), 500
    
    finally:
        # 4. Cleanup: Ensure the downloaded file is deleted from the temporary storage
        if local_file_path and os.path.exists(local_file_path):
            os.remove(local_file_path)


if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
