from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
import uuid


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two GPS coordinates in meters."""
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class ReportStore:
    """SQLite-backed report storage with spatial-temporal duplicate suppression."""

    def __init__(self, db_path: Path, upload_dir: Path, dup_radius_m: float = 15.0, dup_window_s: float = 60.0):
        self.db_path = db_path
        self.upload_dir = upload_dir
        self.dup_radius_m = dup_radius_m
        self.dup_window_s = dup_window_s
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    defect_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    image_url TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def is_duplicate(self, defect_type: str, latitude: float | None, longitude: float | None, now_dt: datetime) -> str | None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT defect_type, latitude, longitude, created_at FROM reports WHERE defect_type = ? ORDER BY created_at DESC LIMIT 50",
                (defect_type,),
            ).fetchall()

        for row in rows:
            prev_dt = datetime.fromisoformat(row["created_at"])
            dt_sec = (now_dt - prev_dt).total_seconds()
            if dt_sec > self.dup_window_s:
                continue
            if latitude is not None and longitude is not None and row["latitude"] is not None and row["longitude"] is not None:
                dist = haversine_meters(latitude, longitude, row["latitude"], row["longitude"])
                if dist <= self.dup_radius_m:
                    return f"Duplicate {defect_type} within {dist:.1f}m and {dt_sec:.0f}s"
            elif dt_sec <= 8.0:
                return f"Duplicate {defect_type} within {dt_sec:.1f}s cooldown (no GPS)"
        return None

    def add_report(
        self,
        defect_type: str,
        severity: str,
        confidence: float,
        latitude: float | None,
        longitude: float | None,
        image_bytes: bytes,
    ) -> dict:
        now_dt = datetime.now(timezone.utc)
        dup_reason = self.is_duplicate(defect_type, latitude, longitude, now_dt)
        if dup_reason:
            return {"suppressed": True, "reason": dup_reason, "report": None}

        report_id = uuid.uuid4().hex[:12]
        filename = f"{report_id}.jpg"
        (self.upload_dir / filename).write_bytes(image_bytes)
        image_url = f"/uploads/{filename}"
        created_at = now_dt.isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (id, defect_type, severity, confidence, latitude, longitude, image_url, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (report_id, defect_type, severity, confidence, latitude, longitude, image_url, created_at),
            )
            conn.commit()

        report = {
            "id": report_id,
            "defect_type": defect_type,
            "severity": severity,
            "confidence": round(float(confidence), 4),
            "latitude": latitude,
            "longitude": longitude,
            "image_url": image_url,
            "created_at": created_at,
        }
        return {"suppressed": False, "reason": None, "report": report}

    def list_reports(self, limit: int = 500) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, defect_type, severity, confidence, latitude, longitude, image_url, created_at FROM reports ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_reports(self):
        with self._connect() as conn:
            conn.execute("DELETE FROM reports")
            conn.commit()
        for f in self.upload_dir.glob("*.jpg"):
            f.unlink(missing_ok=True)
