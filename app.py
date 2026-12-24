from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import secrets
import hmac
import sqlite3
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, session
from werkzeug.middleware.proxy_fix import ProxyFix
import pandas as pd

from project_config import load_params

PARAMS = load_params()
ALLOCATION_WEIGHTS = PARAMS["allocation_weights"]

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("MATCHMOMENT_DB", BASE_DIR / "matchmoment.db"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path(os.environ.get("MATCHMOMENT_MODEL", BASE_DIR / "models" / "adoption_model.joblib"))

app = Flask(__name__)
app.secret_key = os.environ.get("MATCHMOMENT_SECRET_KEY") or secrets.token_hex(32)
app.config.update(
    MAX_CONTENT_LENGTH=8 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("MATCHMOMENT_COOKIE_SECURE", "0") == "1",
    SESSION_REFRESH_EACH_REQUEST=False,
)
ADMIN_TOKEN = os.environ.get("MATCHMOMENT_ADMIN_TOKEN", "").strip()
NETWORK_DAILY_LIMIT = max(20, int(os.environ.get("MATCHMOMENT_NETWORK_DAILY_LIMIT", "120")))
if os.environ.get("MATCHMOMENT_TRUST_PROXY", "0") == "1":
    # Enable only when one trusted reverse proxy overwrites X-Forwarded-For.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=0, x_port=0, x_prefix=0)
RATE_LIMIT_SALT = os.environ.get("MATCHMOMENT_RATE_LIMIT_SALT") or app.secret_key


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response

DEMO_SHELTERS = [
    ("Paws Haven", "Kuala Lumpur", 5, 12, 185, 2400, 900, 3600),
    ("Second Chance Rescue", "Petaling Jaya", 11, 4, 230, 3100, 1250, 4200),
    ("Olive Tree Shelter", "Johor Bahru", 18, 16, 145, 1850, 700, 2400),
    ("Little Steps Animal Care", "George Town", 7, 8, 170, 2200, 820, 3000),
    ("Coastal Tails", "Ipoh", 23, 19, 125, 1400, 600, 2000),
    ("Safe Paws Network", "Kuching", 3, 6, 210, 3600, 1400, 4500),
]

DEMO_ANIMALS = [
    # shelter, animal id, name, species, risk of not being adopted within 100 days
    ("Paws Haven", "PH-001", "Milo", "Dog", .91), ("Paws Haven", "PH-002", "Luna", "Cat", .83),
    ("Paws Haven", "PH-003", "Ollie", "Dog", .72), ("Paws Haven", "PH-004", "Misty", "Cat", .38),
    ("Paws Haven", "PH-005", "Biscuit", "Dog", .67),
    ("Second Chance Rescue", "SC-001", "Coco", "Cat", .89), ("Second Chance Rescue", "SC-002", "Rex", "Dog", .76),
    ("Second Chance Rescue", "SC-003", "Poppy", "Dog", .62), ("Second Chance Rescue", "SC-004", "Nina", "Cat", .54),
    ("Olive Tree Shelter", "OT-001", "Simba", "Cat", .81), ("Olive Tree Shelter", "OT-002", "Patch", "Dog", .59),
    ("Olive Tree Shelter", "OT-003", "Maya", "Cat", .43), ("Olive Tree Shelter", "OT-004", "Rocky", "Dog", .31),
    ("Little Steps Animal Care", "LS-001", "Daisy", "Dog", .94), ("Little Steps Animal Care", "LS-002", "Nour", "Cat", .86),
    ("Little Steps Animal Care", "LS-003", "Ziggy", "Dog", .74), ("Little Steps Animal Care", "LS-004", "Mimi", "Cat", .49),
    ("Coastal Tails", "CT-001", "Sandy", "Dog", .57), ("Coastal Tails", "CT-002", "Blue", "Cat", .34),
    ("Coastal Tails", "CT-003", "Teddy", "Dog", .27), ("Coastal Tails", "CT-004", "Lily", "Cat", .45),
    ("Safe Paws Network", "SP-001", "Shadow", "Dog", .97), ("Safe Paws Network", "SP-002", "Peanut", "Cat", .88),
    ("Safe Paws Network", "SP-003", "Mocha", "Dog", .79), ("Safe Paws Network", "SP-004", "Pearl", "Cat", .69),
]


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


@lru_cache(maxsize=2)
def _load_model_artifact(path: str, modified_ns: int) -> dict[str, Any]:
    """Load the saved model once per artifact version and reject sklearn mismatches."""
    import joblib
    import sklearn

    bundle = joblib.load(path)
    trained_with = (bundle.get("environment") or {}).get("scikit_learn")
    if trained_with and trained_with != sklearn.__version__:
        raise RuntimeError(
            f"Model uses scikit-learn {trained_with}; this environment has {sklearn.__version__}. "
            "Install the project requirements to load the artifact safely."
        )
    if "pipeline" not in bundle or not hasattr(bundle["pipeline"], "predict_proba"):
        raise RuntimeError("The model artifact does not contain a prediction pipeline.")
    return bundle


MODEL_B64_PATH = BASE_DIR / "models" / "adoption_model.joblib.b64"
MODEL_SHA256 = "cc775f6d80c5ab23827f675c2458988436076b778acd39b255380536efc4361f"


def _materialize_bundled_model() -> Path | None:
    """Decode the base64 model shipped in the repo, verifying its checksum.

    The artifact is stored as text so a plain `git clone` can score CSVs
    immediately, without downloading PetFinder data or retraining.
    """
    if MODEL_PATH.is_file():
        return MODEL_PATH
    if not MODEL_B64_PATH.is_file():
        return None
    raw = base64.b64decode(MODEL_B64_PATH.read_bytes(), validate=False)
    if hashlib.sha256(raw).hexdigest() != MODEL_SHA256:
        raise RuntimeError("Bundled model checksum mismatch; refusing to load it.")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(".joblib.tmp")
    tmp.write_bytes(raw)
    tmp.replace(MODEL_PATH)
    return MODEL_PATH


def load_model_bundle() -> dict[str, Any] | None:
    path = _materialize_bundled_model()
    if path is None:
        return None
    stat = path.stat()
    return _load_model_artifact(str(path), stat.st_mtime_ns)


def init_db() -> None:
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS shelters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL DEFAULT '',
            food_days REAL NOT NULL DEFAULT 14,
            medical_days REAL NOT NULL DEFAULT 14,
            daily_cost REAL NOT NULL DEFAULT 150,
            funding_gap REAL NOT NULL DEFAULT 1500,
            campaign_reach REAL NOT NULL DEFAULT 500,
            match_cap REAL NOT NULL DEFAULT 2500,
            is_demo INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS animals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            animal_id TEXT NOT NULL UNIQUE,
            shelter_id INTEGER NOT NULL REFERENCES shelters(id) ON DELETE CASCADE,
            name TEXT NOT NULL DEFAULT 'Unnamed',
            species TEXT NOT NULL DEFAULT 'Unknown',
            risk_100d REAL NOT NULL CHECK(risk_100d >= 0 AND risk_100d <= 1),
            source TEXT NOT NULL DEFAULT 'demo'
        );
        CREATE TABLE IF NOT EXISTS allocation_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            budget REAL NOT NULL,
            total_allocated REAL NOT NULL,
            result_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sponsor_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            campaign_budget REAL NOT NULL DEFAULT 2500,
            dollars_per_point REAL NOT NULL DEFAULT 0.05,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS engagement_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            animal_pk INTEGER NOT NULL REFERENCES animals(id) ON DELETE CASCADE,
            supporter_hash TEXT NOT NULL,
            request_id TEXT NOT NULL UNIQUE,
            action TEXT NOT NULL CHECK (action IN ('save', 'share', 'support')),
            points INTEGER NOT NULL,
            matched_amount REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_engagement_supporter_time
            ON engagement_events (supporter_hash, created_at);
        CREATE INDEX IF NOT EXISTS idx_engagement_animal
            ON engagement_events (animal_pk, created_at);
        CREATE TABLE IF NOT EXISTS rate_limit_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_hash TEXT NOT NULL,
            action TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_rate_limit_source_action_time
            ON rate_limit_events (source_hash, action, created_at);
        """)
        conn.execute("""INSERT OR IGNORE INTO sponsor_settings
            (id, campaign_budget, dollars_per_point, updated_at) VALUES (1, 2500, 0.05, ?)""",
            (datetime.now(timezone.utc).isoformat(),))
        count = conn.execute("SELECT COUNT(*) FROM shelters").fetchone()[0]
        if count == 0:
            for row in DEMO_SHELTERS:
                conn.execute("""INSERT INTO shelters
                    (name, city, food_days, medical_days, daily_cost, funding_gap, campaign_reach, match_cap, is_demo)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)""", row)
            ids = {r["name"]: r["id"] for r in conn.execute("SELECT id, name FROM shelters")}
            for shelter, animal_id, name, species, risk in DEMO_ANIMALS:
                conn.execute("""INSERT INTO animals (animal_id, shelter_id, name, species, risk_100d, source)
                    VALUES (?, ?, ?, ?, ?, 'demo')""", (animal_id, ids[shelter], name, species, risk))


def _session_identity() -> str:
    """Return a server-issued anonymous browser-session identity."""
    identity = session.get("supporter_id")
    if not identity:
        identity = secrets.token_urlsafe(32)
        session["supporter_id"] = identity
    return hmac.new(
        RATE_LIMIT_SALT.encode("utf-8"),
        ("matchmoment-session-v2:" + identity).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _request_source_hash() -> str:
    """Hash the immediate peer address; never persist the raw address."""
    address = request.remote_addr or "unknown"
    return hmac.new(RATE_LIMIT_SALT.encode("utf-8"), address.encode("utf-8"), hashlib.sha256).hexdigest()


def _consume_rate_limit(
    conn: sqlite3.Connection, action: str, limit: int, window_hours: int
) -> bool:
    now = datetime.now(timezone.utc)
    start = (now - timedelta(hours=window_hours)).isoformat()
    source_hash = _request_source_hash()
    count = conn.execute(
        "SELECT COUNT(*) FROM rate_limit_events WHERE source_hash=? AND action=? AND created_at>=?",
        (source_hash, action, start),
    ).fetchone()[0]
    if int(count) >= limit:
        return False
    conn.execute(
        "INSERT INTO rate_limit_events (source_hash, action, created_at) VALUES (?, ?, ?)",
        (source_hash, action, now.isoformat()),
    )
    conn.execute(
        "DELETE FROM rate_limit_events WHERE created_at<?",
        ((now - timedelta(days=3)).isoformat(),),
    )
    return True


def csrf_required(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        supplied = request.headers.get("X-CSRF-Token", "")
        expected = session.get("csrf_token", "")
        if not supplied or not expected or not secrets.compare_digest(supplied, expected):
            return jsonify({"error": "Session check failed. Refresh the page and try again."}), 403
        return function(*args, **kwargs)
    return wrapped


def admin_required(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        if not ADMIN_TOKEN:
            return jsonify({"error": "This management action is disabled on the public demo."}), 403
        authorization = request.headers.get("Authorization", "")
        supplied = authorization.removeprefix("Bearer ").strip()
        if not supplied or not secrets.compare_digest(supplied, ADMIN_TOKEN):
            return jsonify({"error": "Administrator authorization is required."}), 403
        return function(*args, **kwargs)
    return wrapped


@app.get("/api/demo/session")
def demo_session():
    if not session.get("csrf_token"):
        session["csrf_token"] = secrets.token_urlsafe(32)
    _session_identity()
    return jsonify({"csrf_token": session["csrf_token"]})


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def shelter_rows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("""
        SELECT s.*,
               COUNT(a.id) AS animal_count,
               AVG(a.risk_100d) AS avg_risk,
               SUM(CASE WHEN a.risk_100d >= 0.65 THEN 1 ELSE 0 END) AS high_risk_count,
               SUM(CASE WHEN a.source IN ('model_import', 'real_model') THEN 1 ELSE 0 END) AS imported_count
        FROM shelters s LEFT JOIN animals a ON a.shelter_id = s.id
        GROUP BY s.id ORDER BY s.name
    """).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["avg_risk"] = float(d["avg_risk"] or 0)
        d["high_risk_count"] = int(d["high_risk_count"] or 0)
        d["animal_count"] = int(d["animal_count"] or 0)
        d["imported_count"] = int(d["imported_count"] or 0)
        # Transparent operational score: supplies + animal risk + funding gap + reach.
        food_urgency = clamp((21 - float(d["food_days"])) / 21)
        medical_urgency = clamp((21 - float(d["medical_days"])) / 21)
        supply_score = 0.6 * food_urgency + 0.4 * medical_urgency
        gap_score = clamp(float(d["funding_gap"]) / max(float(d["match_cap"]), 1))
        d["supply_score"] = supply_score
        d["priority_score"] = (
            ALLOCATION_WEIGHTS["supply_runway_urgency"] * supply_score
            + ALLOCATION_WEIGHTS["average_adoption_risk"] * d["avg_risk"]
            + ALLOCATION_WEIGHTS["funding_gap"] * gap_score
            + ALLOCATION_WEIGHTS["campaign_reach"] * clamp(float(d["campaign_reach"]) / 1500)
        )
        d["priority_score"] = round(d["priority_score"], 4)
        result.append(d)
    return result


def allocate_budget(shelters: list[dict[str, Any]], budget: float) -> tuple[list[dict[str, Any]], float]:
    """Weighted water-filling allocation in cents with hard per-shelter caps."""
    budget_cents = max(0, int(math.floor(float(budget) * 100 + 1e-9)))
    result = []
    active = []
    for shelter in shelters:
        cap = max(0.0, min(float(shelter["funding_gap"]), float(shelter["match_cap"])))
        item = dict(shelter)
        item["allocation"] = 0.0
        item["allocation_cap"] = math.floor(cap * 100 + 1e-9) / 100
        item["_cap_cents"] = int(math.floor(cap * 100 + 1e-9))
        item["_allocated_cents"] = 0
        result.append(item)
        if item["_cap_cents"] > 0:
            active.append(item)

    remaining_cents = budget_cents
    while remaining_cents > 0 and active:
        weights = {id(item): max(float(item["priority_score"]), 0.01) for item in active}
        total_weight = sum(weights.values())
        capped_now = []
        for item in active:
            share_cents = remaining_cents * weights[id(item)] / total_weight
            room_cents = item["_cap_cents"] - item["_allocated_cents"]
            if share_cents >= room_cents:
                capped_now.append(item)

        if capped_now:
            # Fill capped shelters, then redistribute the remainder among those still open.
            for item in capped_now:
                room = item["_cap_cents"] - item["_allocated_cents"]
                item["_allocated_cents"] += room
                remaining_cents -= room
                active.remove(item)
            continue

        # No cap is reached: distribute whole cents by largest fractional remainder.
        shares = []
        assigned = 0
        for item in active:
            exact = remaining_cents * weights[id(item)] / total_weight
            base = int(math.floor(exact))
            shares.append((item, base, exact - base))
            assigned += base
        for item, base, _fraction in shares:
            item["_allocated_cents"] += base
        pennies_left = remaining_cents - assigned
        shares.sort(key=lambda entry: entry[2], reverse=True)
        for item, _base, _fraction in shares[:pennies_left]:
            if item["_allocated_cents"] < item["_cap_cents"]:
                item["_allocated_cents"] += 1
        remaining_cents = 0

    total_cents = 0
    for item in result:
        item["allocation"] = item["_allocated_cents"] / 100
        item["allocation_pct"] = 0.0
        total_cents += item["_allocated_cents"]
    total_allocated = total_cents / 100
    for item in result:
        item["allocation_pct"] = round((item["allocation"] / total_allocated * 100), 1) if total_allocated else 0
        item.pop("_cap_cents", None)
        item.pop("_allocated_cents", None)
    result.sort(key=lambda x: (x["allocation"], x["priority_score"]), reverse=True)
    return result, round(max(0, budget_cents - total_cents) / 100, 2)


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "The uploaded file is larger than the 8 MB demo limit."}), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/model/status")
def model_status():
    """Report the installed model artifact and the validation evidence it carries."""
    try:
        bundle = load_model_bundle()
        if bundle is None:
            return jsonify({"available": False, "message": "No trained model artifact found."})
        validation = bundle.get("validation", {})
        return jsonify({
            "available": True,
            "model_name": bundle.get("model_name", "unknown"),
            "training_rows": bundle.get("training_rows"),
            "created_at": bundle.get("created_at"),
            "target": bundle.get("target"),
            "validation_protocol": bundle.get("validation_protocol"),
            "validation": validation,
            "dataset_file": bundle.get("dataset_file"),
            "data_source": bundle.get("data_source", "Historical PetFinder Adoption Prediction dataset (legacy external data)"),
            "data_scope_note": bundle.get("data_scope_note", "Validation is internal to historical data and is not external shelter validation."),
            "source_competition": bundle.get("source_competition", "PetFinder Adoption Prediction (2019)"),
            "target_scope_note": bundle.get("target_scope_note", "Historical non-adoption label only; not donation propensity or medical urgency."),
            "environment": bundle.get("environment", {}),
            "feature_count": len(bundle.get("features", [])),
        })
    except Exception as exc:
        return jsonify({"available": False, "message": "The saved model could not be loaded. Check the pinned runtime requirements and model artifact."}), 503


@app.get("/api/dashboard")
def dashboard():
    with db() as conn:
        shelters = shelter_rows(conn)
        animals = [dict(r) for r in conn.execute("""
            SELECT a.animal_id, a.name, a.species, a.risk_100d, a.source, s.name AS shelter_name, s.city
            FROM animals a JOIN shelters s ON s.id = a.shelter_id ORDER BY a.risk_100d DESC
        """).fetchall()]
        history = [dict(r) for r in conn.execute("SELECT id, created_at, budget, total_allocated FROM allocation_runs ORDER BY id DESC LIMIT 5")]
    return jsonify({"shelters": shelters, "animals": animals, "history": history,
                    "summary": {"animal_count": len(animals), "high_risk_count": sum(a["risk_100d"] >= .65 for a in animals),
                                "shelter_count": len(shelters), "critical_shelters": sum(s["food_days"] <= 7 or s["medical_days"] <= 7 for s in shelters),
                                "demo_mode": any(s["is_demo"] for s in shelters)}})


def community_snapshot(conn: sqlite3.Connection) -> dict[str, Any]:
    settings = dict(conn.execute("SELECT campaign_budget, dollars_per_point FROM sponsor_settings WHERE id=1").fetchone())
    totals = conn.execute("""SELECT COUNT(*) AS event_count,
        COUNT(DISTINCT supporter_hash) AS participant_count,
        COALESCE(SUM(points), 0) AS points,
        COALESCE(SUM(matched_amount), 0) AS matched_amount
        FROM engagement_events""").fetchone()
    matched = float(totals["matched_amount"] or 0)
    settings["remaining_budget"] = round(max(0, float(settings["campaign_budget"]) - matched), 2)
    shelters = [dict(r) for r in conn.execute("""SELECT s.id, s.name, s.city,
        COUNT(e.id) AS event_count, COALESCE(SUM(e.points),0) AS points,
        COALESCE(SUM(e.matched_amount),0) AS matched_amount
        FROM shelters s LEFT JOIN animals a ON a.shelter_id=s.id
        LEFT JOIN engagement_events e ON e.animal_pk=a.id
        GROUP BY s.id ORDER BY matched_amount DESC, event_count DESC, s.name""").fetchall()]
    animals = [dict(r) for r in conn.execute("""SELECT a.animal_id, a.name, a.species, a.risk_100d,
        s.name AS shelter_name, COUNT(e.id) AS event_count,
        COALESCE(SUM(e.points),0) AS points, COALESCE(SUM(e.matched_amount),0) AS matched_amount
        FROM animals a JOIN shelters s ON s.id=a.shelter_id
        LEFT JOIN engagement_events e ON e.animal_pk=a.id
        GROUP BY a.id ORDER BY a.risk_100d DESC, event_count DESC LIMIT 12""").fetchall()]
    return {"settings": settings, "totals": dict(totals), "shelters": shelters, "animals": animals}


@app.get("/api/community/dashboard")
def community_dashboard():
    with db() as conn:
        return jsonify(community_snapshot(conn))


@app.post("/api/sponsor/settings")
@csrf_required
@admin_required
def update_sponsor_settings():
    payload = request.get_json(silent=True) or {}
    try:
        budget = float(payload.get("campaign_budget"))
        rate = float(payload.get("dollars_per_point"))
        if not math.isfinite(budget) or not math.isfinite(rate) or budget < 0 or budget > 1_000_000_000 or rate < 0 or rate > 100:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({"error": "Enter a non-negative campaign budget and match rate within the allowed limits."}), 400
    with db() as conn:
        already_matched = float(conn.execute("SELECT COALESCE(SUM(matched_amount),0) FROM engagement_events").fetchone()[0])
        if budget + 1e-9 < already_matched:
            return jsonify({"error": f"Campaign pool cannot be lower than the {already_matched:.2f} already simulated. Reset the demo to clear its event history."}), 400
        conn.execute("UPDATE sponsor_settings SET campaign_budget=?, dollars_per_point=?, updated_at=? WHERE id=1",
                     (round(budget, 2), round(rate, 4), datetime.now(timezone.utc).isoformat()))
    return jsonify({"ok": True})


@app.post("/api/engagements")
@csrf_required
def record_engagement():
    """Record a deduplicated, rate-limited demo action and simulate its sponsor match."""
    payload = request.get_json(silent=True) or {}
    animal_id = str(payload.get("animal_id", "")).strip()
    request_id = str(payload.get("request_id", "")).strip()
    action = str(payload.get("action", "")).strip().lower()
    points_by_action = {"save": 2, "share": 5, "support": 3}
    if action not in points_by_action:
        return jsonify({"error": "Choose a supported engagement action."}), 400
    if not animal_id or len(animal_id) > 120:
        return jsonify({"error": "Animal ID is required."}), 400
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", request_id):
        return jsonify({"error": "Refresh the page and try again; the event request ID is invalid."}), 400
    supporter_hash = _session_identity()
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    window_start = (now - timedelta(hours=24)).isoformat()
    try:
        with db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM engagement_events WHERE created_at<?",
                ((now - timedelta(days=30)).isoformat(),),
            )
            previous = conn.execute("SELECT action, points, matched_amount FROM engagement_events WHERE request_id=?", (request_id,)).fetchone()
            if previous:
                return jsonify({"duplicate": True, "action": previous["action"], "points": previous["points"],
                                "matched_amount": previous["matched_amount"], "message": "This event was already counted."})
            animal = conn.execute("SELECT id FROM animals WHERE animal_id=?", (animal_id,)).fetchone()
            if animal is None:
                return jsonify({"error": "That animal is no longer available in this workspace."}), 404
            duplicate = conn.execute("""SELECT 1 FROM engagement_events
                WHERE supporter_hash=? AND animal_pk=? AND action=? AND created_at>=? LIMIT 1""",
                (supporter_hash, animal["id"], action, window_start)).fetchone()
            if duplicate:
                return jsonify({"error": "This action for this animal was already counted in the last 24 hours."}), 409
            recent_count = conn.execute("SELECT COUNT(*) FROM engagement_events WHERE supporter_hash=? AND created_at>=?",
                                        (supporter_hash, window_start)).fetchone()[0]
            if recent_count >= 30:
                return jsonify({"error": "Daily engagement limit reached for this anonymous browser session."}), 429
            if not _consume_rate_limit(conn, "engagement", limit=NETWORK_DAILY_LIMIT, window_hours=24):
                return jsonify({"error": "This network has reached the public demo's daily activity limit. Please try again later."}), 429
            settings = conn.execute("SELECT campaign_budget, dollars_per_point FROM sponsor_settings WHERE id=1").fetchone()
            matched_so_far = float(conn.execute("SELECT COALESCE(SUM(matched_amount),0) FROM engagement_events").fetchone()[0])
            remaining = max(0.0, float(settings["campaign_budget"]) - matched_so_far)
            points = points_by_action[action]
            simulated_match = round(min(points * float(settings["dollars_per_point"]), remaining), 2)
            conn.execute("""INSERT INTO engagement_events
                (animal_pk, supporter_hash, request_id, action, points, matched_amount, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (animal["id"], supporter_hash, request_id, action, points, simulated_match, now_iso))
            return jsonify({"duplicate": False, "action": action, "points": points,
                            "matched_amount": simulated_match,
                            "message": "Action accepted; sponsor match is simulated in this demo. No funds are collected or transferred."})
    except sqlite3.IntegrityError:
        return jsonify({"error": "This event was already submitted."}), 409


@app.post("/api/allocate")
@csrf_required
def allocate():
    payload = request.get_json(silent=True) or {}
    try:
        budget = float(payload.get("budget", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Enter a valid sponsor budget."}), 400
    if not math.isfinite(budget) or budget <= 0 or budget > 1_000_000_000:
        return jsonify({"error": "Budget must be greater than zero and no more than 1,000,000,000."}), 400
    with db() as conn:
        if not _consume_rate_limit(conn, "allocation", limit=60, window_hours=1):
            return jsonify({"error": "Too many allocation previews from this network. Try again shortly."}), 429
        shelters = shelter_rows(conn)
        plan, unallocated = allocate_budget(shelters, budget)
        total = round(sum(x["allocation"] for x in plan), 2)
    return jsonify({"budget": round(budget, 2), "allocated": total, "unallocated": unallocated, "items": plan})


@app.post("/api/animals/score")
@csrf_required
def score_raw_animals():
    """Score raw PetFinder-style listing rows with the trained real-data model."""
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Upload a CSV file."}), 400
    try:
        bundle = load_model_bundle()
        if bundle is None:
            return jsonify({"error": "No trained adoption model is installed."}), 409

        from model_utils import FEATURES, FEATURE_RANGES, prepare_features

        raw = uploaded.stream.read()
        if not raw:
            raise ValueError("The CSV file is empty.")
        csv_text = raw.decode("utf-8-sig")
        header_reader = csv.reader(io.StringIO(csv_text))
        raw_headers = next((row for row in header_reader if row), [])
        if not raw_headers:
            raise ValueError("The CSV needs a header row.")
        normalized_headers = [str(column).strip().lower() for column in raw_headers]
        if any(not column for column in normalized_headers):
            raise ValueError("The CSV contains an empty column name.")
        if len(normalized_headers) != len(set(normalized_headers)):
            raise ValueError("The CSV contains duplicate column names after case/space normalization.")

        frame = pd.read_csv(io.StringIO(csv_text))
        if frame.empty:
            raise ValueError("The CSV has a header but no animal rows.")
        if len(normalized_headers) != len(frame.columns):
            raise ValueError("The CSV header could not be parsed consistently.")
        if len(frame) > 500:
            raise ValueError("Upload at most 500 animal rows at a time in the public demo.")
        with db() as conn:
            if not _consume_rate_limit(conn, "model_upload", limit=8, window_hours=24):
                return jsonify({"error": "This network has reached the daily model-upload limit for the public demo. Please try again later."}), 429

        original_by_lower = dict(zip(normalized_headers, frame.columns))
        required_meta = ["animal_id", "shelter_name"]
        missing_meta = [name for name in required_meta if name not in original_by_lower]
        missing_features = [name for name in FEATURES if name.lower() not in original_by_lower]
        if missing_meta or missing_features:
            missing = missing_meta + missing_features
            raise ValueError("Missing CSV columns: " + ", ".join(missing))

        records = []
        seen_ids = set()
        for index, (_, row) in enumerate(frame.iterrows()):
            animal_id = str(row[original_by_lower["animal_id"]]).strip()
            shelter_name = str(row[original_by_lower["shelter_name"]]).strip()
            if not animal_id or animal_id.lower() == "nan" or len(animal_id) > 120:
                raise ValueError(f"Row {index + 2}: animal_id must contain 1–120 characters.")
            if not shelter_name or shelter_name.lower() == "nan" or len(shelter_name) > 120:
                raise ValueError(f"Row {index + 2}: shelter_name must contain 1–120 characters.")
            if animal_id in seen_ids:
                raise ValueError(f"Duplicate animal_id in CSV: {animal_id}.")
            seen_ids.add(animal_id)

            def optional_text(column: str, default: str) -> str:
                source_column = original_by_lower.get(column)
                if source_column is None or pd.isna(row[source_column]):
                    return default
                value = str(row[source_column]).strip()
                if len(value) > 120:
                    raise ValueError(f"Row {index + 2}: {column} must be 120 characters or fewer.")
                return value or default

            records.append({
                "animal_id": animal_id,
                "shelter_name": shelter_name,
                "name": optional_text("name", "Unnamed"),
                "species": optional_text("species", "Unknown"),
            })

        numeric = pd.DataFrame()
        for feature in FEATURES:
            source_column = original_by_lower[feature.lower()]
            parsed = pd.to_numeric(frame[source_column], errors="coerce")
            invalid = frame[source_column].notna() & parsed.isna()
            if bool(invalid.any()):
                first_row = int(invalid[invalid].index[0]) + 2
                raise ValueError(f"Row {first_row}: {feature} must be numeric or blank.")
            finite_values = parsed.dropna()
            if any(not math.isfinite(float(value)) for value in finite_values):
                raise ValueError(f"{feature} contains an infinite value.")
            low, high = FEATURE_RANGES[feature]
            if bool(((finite_values < low) | (finite_values > high)).any()):
                raise ValueError(f"{feature} must be within the historical training range {low}–{high}.")
            numeric[feature] = parsed
        if bool((numeric.notna().sum(axis=1) < 5).any()):
            raise ValueError("Each row must contain at least five usable model features.")

        # Check all referenced shelters before spending CPU on model inference.
        requested_shelters = {record["shelter_name"].casefold() for record in records}
        with db() as conn:
            existing_shelters = {str(row[0]).casefold() for row in conn.execute("SELECT name FROM shelters")}
            unknown_shelters = sorted(requested_shelters - existing_shelters)
            if unknown_shelters:
                raise ValueError("Unknown shelter profile(s): " + ", ".join(unknown_shelters) + ". The public demo only accepts the included illustrative shelter profiles; it will not invent shelter-need data.")

        probabilities = bundle["pipeline"].predict_proba(prepare_features(numeric))[:, 1]
        if not all(math.isfinite(float(value)) and 0 <= float(value) <= 1 for value in probabilities):
            raise ValueError("The model returned an invalid probability.")

        for index, record in enumerate(records):
            record["risk"] = float(probabilities[index])
            if not math.isfinite(record["risk"]) or not 0 <= record["risk"] <= 1:
                raise ValueError("The model returned an invalid probability.")

        imported = 0
        with db() as conn:
            current_imported = int(conn.execute(
                "SELECT COUNT(*) FROM animals WHERE source='real_model'"
            ).fetchone()[0])
            if current_imported + len(records) > 1000:
                raise ValueError("The shared demo can hold at most 1,000 model-scored records. Ask the administrator to reset the demo before adding more.")
            for record in records:
                shelter = conn.execute(
                    "SELECT id FROM shelters WHERE lower(name)=lower(?)",
                    (record["shelter_name"],),
                ).fetchone()
                if shelter is None:
                    raise ValueError(
                        f"Unknown shelter '{record['shelter_name']}'. The public demo only accepts the included illustrative shelter profiles; it will not invent shelter-need data."
                    )
                existing = conn.execute(
                    "SELECT source FROM animals WHERE animal_id=?", (record["animal_id"],)
                ).fetchone()
                if existing and existing["source"] == "demo":
                    raise ValueError(
                        f"Animal ID '{record['animal_id']}' is reserved by an illustrative demo record. Choose a new ID."
                    )
                conn.execute("""INSERT INTO animals (animal_id, shelter_id, name, species, risk_100d, source)
                    VALUES (?, ?, ?, ?, ?, 'real_model')
                    ON CONFLICT(animal_id) DO UPDATE SET shelter_id=excluded.shelter_id,
                    name=excluded.name, species=excluded.species, risk_100d=excluded.risk_100d,
                    source='real_model'""",
                    (record["animal_id"], shelter["id"], record["name"], record["species"], record["risk"]))
                imported += 1

        high_count = sum(float(record["risk"]) >= 0.65 for record in records)
        watch_count = sum(0.40 <= float(record["risk"]) < 0.65 for record in records)
        average_risk = sum(float(record["risk"]) for record in records) / len(records)
        return jsonify({
            "imported": imported,
            "model_name": bundle.get("model_name", "adoption model"),
            "average_risk": round(average_risk, 4),
            "high_risk_count": high_count,
            "watch_count": watch_count,
            "low_risk_count": imported - high_count - watch_count,
            "records": [
                {"animal_id": r["animal_id"], "shelter_name": r["shelter_name"],
                 "name": r["name"], "species": r["species"],
                 "risk_100d": round(float(r["risk"]), 6), "source": "real_model"}
                for r in records
            ],
            "message": f"Scored and saved {imported} fresh animal records with the bundled historical adoption-risk model. This is not local-shelter validation.",
        })
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError, KeyError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Scoring failed. Check that the saved model matches this project's training code."}), 500


@app.post("/api/animals/import")
@csrf_required
@admin_required
def import_predictions():
    uploaded = request.files.get("file")
    if not uploaded or not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "Upload a CSV file."}), 400
    try:
        raw = uploaded.stream.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(raw))
        if not reader.fieldnames:
            raise ValueError("CSV needs a header row.")
        headers = {h.strip().lower() for h in reader.fieldnames if h}
        id_col = "animal_id" if "animal_id" in headers else "id" if "id" in headers else None
        shelter_col = "shelter_name" if "shelter_name" in headers else "shelter" if "shelter" in headers else None
        risk_col = "adoption_risk_100d" if "adoption_risk_100d" in headers else "risk_100d" if "risk_100d" in headers else "risk_score" if "risk_score" in headers else None
        if not id_col or not shelter_col or not risk_col:
            raise ValueError("Required columns: animal_id, shelter_name, adoption_risk_100d. Optional: name, species.")
        imported = 0
        rows = list(reader)
        if len(rows) > 500:
            raise ValueError("Import at most 500 rows at a time.")
        seen_ids = set()
        with db() as conn:
            for row in rows:
                # Normalize header whitespace/case.
                row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                animal_id = row.get(id_col, "")
                shelter_name = row.get(shelter_col, "")
                if not animal_id or not shelter_name:
                    raise ValueError("Each imported row needs animal_id and shelter_name.")
                if len(animal_id) > 120 or animal_id in seen_ids:
                    raise ValueError("Animal IDs must be unique and 120 characters or fewer.")
                seen_ids.add(animal_id)
                risk = float(row.get(risk_col, ""))
                if risk > 1 and risk <= 100:
                    risk /= 100
                if not math.isfinite(risk) or risk < 0 or risk > 1:
                    raise ValueError(f"Risk must be 0–1 (or 0–100) for animal {animal_id}.")
                shelter = conn.execute("SELECT id FROM shelters WHERE lower(name)=lower(?)", (shelter_name,)).fetchone()
                if shelter is None:
                    raise ValueError(f"Unknown shelter '{shelter_name}'. Create and verify its profile before importing predictions.")
                shelter_id = shelter["id"]
                existing = conn.execute("SELECT source FROM animals WHERE animal_id=?", (animal_id,)).fetchone()
                if existing and existing["source"] == "demo":
                    raise ValueError(f"Animal ID '{animal_id}' is reserved by a demo record.")
                name = row.get("name") or "Unnamed"
                species = row.get("species") or "Unknown"
                conn.execute("""INSERT INTO animals (animal_id, shelter_id, name, species, risk_100d, source)
                    VALUES (?, ?, ?, ?, ?, 'model_import')
                    ON CONFLICT(animal_id) DO UPDATE SET shelter_id=excluded.shelter_id, name=excluded.name,
                    species=excluded.species, risk_100d=excluded.risk_100d, source='model_import'""",
                    (animal_id, shelter_id, name, species, risk))
                imported += 1
        return jsonify({"imported": imported, "message": f"Imported or updated {imported} model predictions."})
    except (UnicodeDecodeError, csv.Error, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/shelters/<int:shelter_id>")
@csrf_required
@admin_required
def update_shelter(shelter_id: int):
    payload = request.get_json(silent=True) or {}
    required = ["food_days", "medical_days", "daily_cost", "funding_gap", "campaign_reach", "match_cap"]
    try:
        values = [float(payload[k]) for k in required]
        if any(not math.isfinite(x) or x < 0 for x in values):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "All shelter values must be valid non-negative numbers."}), 400
    with db() as conn:
        cur = conn.execute("""UPDATE shelters SET food_days=?, medical_days=?, daily_cost=?, funding_gap=?, campaign_reach=?, match_cap=? WHERE id=?""",
                           (*values, shelter_id))
        if cur.rowcount == 0:
            return jsonify({"error": "Shelter not found."}), 404
    return jsonify({"ok": True})


@app.post("/api/reset-demo")
@csrf_required
@admin_required
def reset_demo():
    with db() as conn:
        conn.execute("DELETE FROM allocation_runs")
        conn.execute("DELETE FROM engagement_events")
        conn.execute("DELETE FROM animals")
        conn.execute("DELETE FROM shelters")
        conn.execute("UPDATE sponsor_settings SET campaign_budget=2500, dollars_per_point=0.05, updated_at=? WHERE id=1",
                     (datetime.now(timezone.utc).isoformat(),))
        for row in DEMO_SHELTERS:
            conn.execute("""INSERT INTO shelters (name, city, food_days, medical_days, daily_cost, funding_gap, campaign_reach, match_cap, is_demo)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)""", row)
        ids = {r["name"]: r["id"] for r in conn.execute("SELECT id, name FROM shelters")}
        for shelter, animal_id, name, species, risk in DEMO_ANIMALS:
            conn.execute("INSERT INTO animals (animal_id, shelter_id, name, species, risk_100d, source) VALUES (?, ?, ?, ?, ?, 'demo')",
                         (animal_id, ids[shelter], name, species, risk))
    return jsonify({"ok": True})


# Initialize the local database for both direct runs and WSGI deployments.
init_db()

if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", 5000)),
        debug=False,
    )
