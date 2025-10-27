import os
import requests
import time
import traceback
from flask import Flask, request, jsonify
from flask_cors import CORS

# ---- Your analysis import(s) ----
from hhi_agent import process_video_hhi
from liftBook import analyze_video_sequential_checks
from pickupNickel import analyze_flexibility_from_video
from putOnRemJacket import analysis
from turn360 import analyze_existing_video  

TMP_DIR = "/tmp"

def get_task_output_path(task_id: int, ext: str = "mp4") -> str:
    """Stable, per-task output path. Same file is replaced each new run."""
    return os.path.join(TMP_DIR, f"task_{task_id}_latest.{ext}")

def get_task_temp_path(task_id: int, ext: str = "mp4") -> str:
    """Unique temp file to render to, then atomically replace the stable path."""
    return os.path.join(TMP_DIR, f"task_{task_id}_{int(time.time())}.{ext}")

# --- Utility: download input video to /tmp ---
def download_video(video_url: str, recording_id: str) -> str | None:
    local_filename = os.path.join(TMP_DIR, f"{recording_id}_{int(time.time())}.mp4")
    print(f"Downloading video from {video_url} -> {local_filename}")
    try:
        with requests.get(video_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(local_filename, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        print("Download complete.")
        return local_filename
    except Exception as e:
        print(f"Error downloading video: {e}")
        return None

# --- Core orchestration per task ---
def process_with_hhi_and_replace(task_id: int, input_video_path: str) -> dict:
    """
    Runs HHI pre-processing for the task into a temp file, then atomically
    replaces the task's stable output path. Returns both paths.
    """
    # Where we ultimately want the latest output to live:
    stable_out = get_task_output_path(task_id, "mp4")

    # Render to a unique temp file first (safer, avoids partial reads)
    temp_out = get_task_temp_path(task_id, "mp4")

    hhi_out_path = process_video_hhi(input_video_path, temp_out) # replace this line with the real call above

    # If your process function returns None or doesn't actually create the file, check here:
    if not hhi_out_path or not os.path.exists(hhi_out_path):
        raise RuntimeError("HHI processing failed or did not produce an output file.")

    # Atomically replace the stable per-task file with the new result
    os.replace(hhi_out_path, stable_out)

    return {
        "temp_output_path": temp_out,   # was the transient render file
        "stable_output_path": stable_out  # is the one to use for any downstream tasks
    }

def run_analysis_for_task(task_id: int, video_path: str) -> dict:
    """
    Routes to task-specific pipelines.
    Each task writes its latest output to /tmp/task_<id>_latest.mp4 (overwritten each run).
    """
    try:
        task_id = int(task_id)
    except ValueError:
        return {"task_status": "FAILED", "error": f"Invalid task ID format: {task_id}"}

    # --- Task 1: Lift a book and put on shelf ---
    if task_id == 1:
        paths = process_with_hhi_and_replace(task_id, video_path)
        metrics = analyze_video_sequential_checks(paths["stable_output_path"])
        return metrics

    if task_id == 2:
        return {"task_status": "PENDING", "error": "Task 4 analysis not implemented yet."}
    
    # --- Task 3: Put on a jacket ---
    if task_id == 3:
        paths = process_with_hhi_and_replace(task_id, video_path)
        metrics = analysis(paths["stable_output_path"])
        return metrics

    # --- Task 4: Pick up a nickel (flexibility) ---
    if task_id == 4:
        # 1) Produce/refresh the per-task HHI output
        paths = process_with_hhi_and_replace(task_id, video_path)
        metrics = analyze_flexibility_from_video(paths["stable_output_path"])
        return metrics

    # --- Task 5: Turn 360 ---
    if task_id == 5:
        paths = process_with_hhi_and_replace(task_id, video_path)
        metrics = analyze_existing_video(paths["stable_output_path"])
        return metrics
    if task_id == 6:
        return {"task_status": "PENDING", "error": "Task 6 analysis not implemented yet."}
    if task_id == 7:
        return {"task_status": "PENDING", "error": "Task 7 analysis not implemented yet."}
    if task_id == 8:
        return {"task_status": "PENDING", "error": "Task 8 analysis not implemented yet."}
    if task_id == 9:
        return {"task_status": "PENDING", "error": "Task 9 analysis not implemented yet."}

    return {"task_status": "FAILED", "error": f"Unknown task ID: {task_id}"}

# --- Flask App ---
app = Flask(__name__)

# Allow all origins (tighten if needed)
CORS(app,
     origins="*",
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
            return jsonify({"error": "Missing 'task_id', 'recording_url', or 'recording_id'"}), 400

        # 1) Download input to /tmp
        local_file_path = download_video(video_url, recording_id)
        if not local_file_path:
            return jsonify({"task_status": "FAILED", "error": "Failed to download video"}), 500

        # 2) Route to the proper task pipeline
        result = run_analysis_for_task(task_id, local_file_path)

        # 3) Return result (include stable output path if available)
        #    Downstream steps can read the latest result at /tmp/task_<id>_latest.mp4
        payload = {
            "recording_id": recording_id,
            "task_id": task_id,
        }
        payload.update(result)

        return jsonify(payload)

    except Exception as e:
        print("🔥 Internal Exception:\n", traceback.format_exc())
        return jsonify({"task_status": "FAILED", "error": "Internal server error", "details": str(e)}), 500

    finally:
        # 4) Cleanup the downloaded input
        if local_file_path and os.path.exists(local_file_path):
            try:
                os.remove(local_file_path)
            except Exception as e:
                print(f"Cleanup warning: could not remove {local_file_path}: {e}")

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
