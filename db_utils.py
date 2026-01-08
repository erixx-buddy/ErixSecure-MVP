from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from models import Job


# ---------------------------------------------------------
# 1. Start the Job (Safe Create)
# ---------------------------------------------------------
def create_job(db: Session, job_id: str, filename: str):
    """
    Creates the job entry.
    Status starts as 'processing'.
    Timestamp is handled automatically by PostgreSQL.
    """
    try:
        new_job = Job(
            job_id=job_id,
            filename=filename,
            status="processing"
            # Note: created_at is auto-filled by the DB engine!
        )
        db.add(new_job)
        db.commit()
        db.refresh(new_job)
        return new_job
    except SQLAlchemyError as e:
        db.rollback()  # ⬅️ CRITICAL: Release lock if error
        print(f"🔥 DB Error creating job {job_id}: {e}")
        raise e  # Stop execution if we can't save to DB


# ---------------------------------------------------------
# 2. Finish the Job (Safe Update)
# ---------------------------------------------------------
def update_job_success(db: Session, job_id: str, result_payload: dict):
    """
    Saves the JSON result safely and marks as completed.
    """
    try:
        job = db.query(Job).filter(Job.job_id == job_id).first()

        if job:
            job.status = "completed"
            job.result_payload = result_payload
            db.commit()
            db.refresh(job)
            return True
        return False

    except SQLAlchemyError as e:
        db.rollback()
        print(f"🔥 DB Error updating success for {job_id}: {e}")
        return False


# ---------------------------------------------------------
# 3. Handle Crashes (Safe Failure Log)
# ---------------------------------------------------------
def update_job_failure(db: Session, job_id: str, error_msg: str):
    """
    Safely marks the job as failed with an error message.
    """
    try:
        job = db.query(Job).filter(Job.job_id == job_id).first()

        if job:
            job.status = "failed"
            job.error_message = str(error_msg)
            db.commit()
            db.refresh(job)
            return True
        return False

    except SQLAlchemyError as e:
        db.rollback()
        print(f"🔥 DB Error logging failure for {job_id}: {e}")
        return False


# ---------------------------------------------------------
# 4. Fetch Results (Read-Only)
# ---------------------------------------------------------
def get_job(db: Session, job_id: str):
    """
    Reads job status and results.
    """
    try:
        return db.query(Job).filter(Job.job_id == job_id).first()
    except SQLAlchemyError as e:
        print(f"🔥 DB Read Error for {job_id}: {e}")
        return None