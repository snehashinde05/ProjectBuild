"""
Optional: add tracking (ByteTrack/DeepSORT) later.
For now, provide a minimal placeholder that returns detections unchanged.
"""

from __future__ import annotations
from typing import List
from src.core.utils import Det

class NoTracker:
    def update(self, dets: List[Det]) -> List[Det]:
        return dets
