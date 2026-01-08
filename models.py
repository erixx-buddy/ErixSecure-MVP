from sqlalchemy import Column, String, DateTime, JSON, Text
from sqlalchemy.sql import func
from database import Base


class Job(Base):
    __tablename__ = "jobs"

    # 1. Identity
    job_id = Column(String, primary_key=True, index=True)

    # 2. Process Tracking (CRITICAL for Frontend)
    filename = Column(String, nullable=False)
    status = Column(String, default="processing", index=True)  # 'processing', 'completed', 'failed'

    # 3. The "Brain" (Stores Alerts + Metrics + Examples + Everything)
    # We dump the entire API response here.
    result_payload = Column(JSON, nullable=True)

    # 4. Debugging
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())