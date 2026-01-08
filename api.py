from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pathlib import Path
import uuid
import shutil
from sqlalchemy.orm import Session

# 🟢 Custom Imports (Your Architecture)
from database import get_db, SessionLocal
import db_utils
from main import run_pipeline, make_json_safe

# --------------------------------------
# App setup
# --------------------------------------

app = FastAPI(
    title="ErixxSecure — Autonomous Anomaly Detection",
    description="Upload network traffic data and receive prioritized security alerts.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------
# Storage Configuration
# --------------------------------------

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE_MB = 1024  # 1GB soft cap


# ❌ REMOVED: JOB_STORE = {} (We use Postgres now)

# --------------------------------------
# Background Worker (Thread-Safe DB)
# --------------------------------------

def run_pipeline_job(job_id: str, csv_path: Path):
    """
    Executes the AI pipeline in a background thread.
    Uses its own Database Session to ensure thread safety.
    """
    # 🟢 1. Open a FRESH database session for this worker
    db = SessionLocal()

    try:
        print(f"🚀 [Job {job_id}] Pipeline started...")

        # 🟢 2. Run the AI Pipeline (CPU Heavy)
        result = run_pipeline(str(csv_path))

        # Ensure JSON safety (NaNs, Infinity, etc.)
        safe_result = make_json_safe(result)

        # 🟢 3. Save Success to PostgreSQL
        db_utils.update_job_success(db, job_id, safe_result)
        print(f"✅ [Job {job_id}] Database updated successfully.")

    except Exception as e:
        print(f"❌ [Job {job_id}] FAILED: {e}")
        # 🟢 4. Save Failure to PostgreSQL
        db_utils.update_job_failure(db, job_id, str(e))

    finally:
        # 🟢 5. Always cleanup
        db.close()  # Close DB connection
        if csv_path.exists():
            csv_path.unlink()  # Delete temp CSV
            print(f"🧹 [Job {job_id}] Temp file cleaned up.")


# --------------------------------------
# Health check
# --------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "engine": "ErixxSecure MVP",
        "database": "PostgreSQL Connected",
        "pipeline": "ready",
    }


# --------------------------------------
# Endpoint 1: Upload & Analyze
# --------------------------------------

@app.post("/analyze")
async def analyze_csv(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        db: Session = Depends(get_db)  # 🟢 Inject DB Session
):
    # 1. Validation
    if not file.filename.endswith(".csv"):
        return JSONResponse(
            status_code=400,
            content={"error": "Only CSV files are supported"}
        )

    # 2. Setup IDs
    job_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{job_id}.csv"

    # 3. Stream upload to disk (Memory Safe)
    size_mb = 0
    with open(file_path, "wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            size_mb += 1
            if size_mb > MAX_UPLOAD_SIZE_MB:
                buffer.close()
                file_path.unlink(missing_ok=True)
                return JSONResponse(
                    status_code=413,
                    content={"error": "File too large (limit: 1GB)"}
                )
            buffer.write(chunk)

    # 🟢 4. Create Job in Database (Status: Processing)
    db_utils.create_job(db, job_id, file.filename)

    # 5. Start Background Task
    background_tasks.add_task(
        run_pipeline_job,
        job_id,
        file_path,
    )

    return {
        "job_id": job_id,
        "status": "processing",
        "message": "Upload successful. Analysis running asynchronously.",
    }


# --------------------------------------
# Endpoint 2: Fetch Results
# --------------------------------------

@app.get("/result/{job_id}")
def get_result(job_id: str, db: Session = Depends(get_db)):  # 🟢 Inject DB Session

    # 🟢 1. Query Database
    job = db_utils.get_job(db, job_id)

    # 2. Handle Not Found
    if not job:
        raise HTTPException(status_code=404, detail="Job ID not found")

    # 3. Handle Statuses
    if job.status == "completed":
        return {
            "status": "completed",
            "result": job.result_payload  # This retrieves the full JSON report
        }

    if job.status == "failed":
        return {
            "status": "failed",
            "error": job.error_message
        }

    # Default: Processing
    return {
        "status": "processing",
        "message": "AI is still analyzing..."
    }