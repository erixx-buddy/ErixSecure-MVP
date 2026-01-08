from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List
import uuid

@dataclass
class Alert:
    alert_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    priority_rank: int = 0

    category: str = ""
    severity: float = 0.0

    count: int = 0
    examples: List[int] = field(default_factory=list)

    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
