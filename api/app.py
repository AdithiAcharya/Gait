"""FastAPI application exposing a video upload endpoint for gait identity prediction.

Run with:
  uvicorn api.app:app --reload --port 8000

Endpoint:
  POST /predict  (multipart/form-data with field 'video')

Returns JSON:
  { "predicted_participant": "Participant_1", "confidence": 0.93, ... }
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from .inference_pipeline import predict_video_identity, load_model, MODEL_PATH

app = FastAPI(title="Gait Identity API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _warm_model():  # noqa: D401
    """Load model once at startup for faster first request."""
    try:
        load_model(MODEL_PATH)
    except Exception as e:  # Model might not exist yet; warn only
        print(f"[Startup Warning] Could not preload model: {e}")


@app.get("/", response_class=HTMLResponse)
def index():
    return """<html><body><h2>Gait Identity API</h2>
<p>POST a video to <code>/predict</code> using form field <code>video</code>.</p>
<form action='/predict' method='post' enctype='multipart/form-data'>
  <input type='file' name='video' accept='video/*' />
  <button>Upload & Predict</button>
</form>
</body></html>"""


@app.post("/predict")
async def predict(video: UploadFile = File(...)):
    if not video.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    suffix = Path(video.filename).suffix
    if suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await video.read()
            if len(content) == 0:
                raise HTTPException(status_code=400, detail="Empty file")
            tmp.write(content)
            temp_path = Path(tmp.name)

        result = predict_video_identity(temp_path)
        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if 'temp_path' in locals() and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@app.get("/health")
def health():
    return {"status": "ok"}


__all__ = ["app"]
