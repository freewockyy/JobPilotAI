"""
auth.py

JobPilot AI - User Authentication and Session Management System.
Lightweight, secure SQLite-backed authentication with PBKDF2-HMAC-SHA256 password hashing
and cryptographically secure session tokens.
"""

import os
import sqlite3
import hashlib
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any

import supabase_store


DEFAULT_DB_PATH = Path("jobpilot_applications") / "users.db"
SESSION_DURATION_DAYS = 30
PBKDF2_ITERATIONS = 100_000


def get_db_path() -> Path:
    """Return database file path, ensuring parent directory exists (uses /tmp on Vercel)."""
    base = Path("/tmp") if os.getenv("VERCEL") else Path(".")
    db_path = base / "jobpilot_applications" / "users.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def get_connection() -> sqlite3.Connection:
    """Open a SQLite database connection with row factory enabled."""
    conn = sqlite3.connect(str(get_db_path()))
    conn.row_factory = sqlite3.Row
    return conn


def init_auth_db():
    """Initialize database tables for users and sessions."""
    conn = get_connection()
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    preferred_title TEXT DEFAULT 'Software Engineer',
                    preferred_location TEXT DEFAULT 'Baltimore, MD',
                    minimum_salary INTEGER DEFAULT 75000,
                    skills TEXT DEFAULT 'Python, SQL, Git, Docker',
                    experience TEXT DEFAULT 'B.S. in Computer Science with software development project experience'
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                )
            """)

            conn.execute("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_token ON sessions(token)")
    finally:
        conn.close()


def hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """Hash a password using PBKDF2 HMAC SHA-256 with a unique salt."""
    if not salt:
        salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS
    )
    return key.hex(), salt


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    """Safely verify candidate password against stored hash."""
    candidate_hash, _ = hash_password(password, salt)
    return secrets.compare_digest(candidate_hash, expected_hash)


def create_user(
    name: str,
    email: str,
    password: str,
    preferred_title: str = "Software Engineer",
    preferred_location: str = "Baltimore, MD",
    minimum_salary: int = 75000,
    skills: str = "Python, SQL, Git, Docker",
    experience: str = "B.S. in Computer Science with software development project experience"
) -> Dict[str, Any]:
    """Register a new user account. Raises ValueError if email is already taken or invalid."""
    email_clean = email.strip().lower()
    name_clean = name.strip()
    if not name_clean:
        raise ValueError("Name cannot be blank.")
    if not email_clean or "@" not in email_clean or "." not in email_clean:
        raise ValueError("Please provide a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    pwd_hash, salt = hash_password(password)
    now_str = datetime.now().isoformat(timespec="seconds")
    title_clean = preferred_title.strip() or "Software Engineer"
    loc_clean = preferred_location.strip() or "Baltimore, MD"
    skills_clean = skills.strip()
    exp_clean = experience.strip()

    if supabase_store.is_supabase_configured():
        created = supabase_store.create_user({
            "name": name_clean,
            "email": email_clean,
            "password_hash": pwd_hash,
            "salt": salt,
            "created_at": now_str,
            "preferred_title": title_clean,
            "preferred_location": loc_clean,
            "minimum_salary": int(minimum_salary),
            "skills": skills_clean,
            "experience": exp_clean,
        })
        return {
            "id": created.get("id"),
            "name": created.get("name", name_clean),
            "email": created.get("email", email_clean),
            "preferred_title": created.get("preferred_title", title_clean),
            "preferred_location": created.get("preferred_location", loc_clean),
            "minimum_salary": created.get("minimum_salary", minimum_salary),
            "skills": created.get("skills", skills_clean),
            "experience": created.get("experience", exp_clean),
            "created_at": created.get("created_at", now_str),
        }

    init_auth_db()

    conn = get_connection()
    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO users (
                    name, email, password_hash, salt, created_at,
                    preferred_title, preferred_location, minimum_salary,
                    skills, experience
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name_clean,
                    email_clean,
                    pwd_hash,
                    salt,
                    now_str,
                    preferred_title.strip() or "Software Engineer",
                    preferred_location.strip() or "Baltimore, MD",
                    minimum_salary,
                    skills.strip(),
                    experience.strip()
                )
            )
            user_id = cursor.lastrowid
            return {
                "id": user_id,
                "name": name_clean,
                "email": email_clean,
                "preferred_title": preferred_title,
                "preferred_location": preferred_location,
                "minimum_salary": minimum_salary,
                "skills": skills,
                "experience": experience,
                "created_at": now_str
            }
    except sqlite3.IntegrityError:
        raise ValueError(f"An account with email '{email_clean}' already exists.")
    finally:
        conn.close()


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate user credentials and return user profile dict if valid, else None."""
    email_clean = email.strip().lower()

    if supabase_store.is_supabase_configured():
        row = supabase_store.get_user_by_email(email_clean)
        if not row:
            return None
        if not verify_password(password, row["salt"], row["password_hash"]):
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "preferred_title": row.get("preferred_title"),
            "preferred_location": row.get("preferred_location"),
            "minimum_salary": row.get("minimum_salary"),
            "skills": row.get("skills"),
            "experience": row.get("experience"),
            "created_at": row.get("created_at"),
        }

    init_auth_db()

    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            SELECT id, name, email, password_hash, salt, created_at,
                   preferred_title, preferred_location, minimum_salary,
                   skills, experience
            FROM users WHERE email = ?
            """,
            (email_clean,)
        )
        row = cursor.fetchone()
        if not row:
            return None

        if not verify_password(password, row["salt"], row["password_hash"]):
            return None

        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "preferred_title": row["preferred_title"],
            "preferred_location": row["preferred_location"],
            "minimum_salary": row["minimum_salary"],
            "skills": row["skills"],
            "experience": row["experience"],
            "created_at": row["created_at"],
        }
    finally:
        conn.close()


def create_session(user_id: int) -> str:
    """Generate a persistent session token for the user."""
    token = secrets.token_hex(32)
    now = datetime.now()
    expires_at = (now + timedelta(days=SESSION_DURATION_DAYS)).isoformat(timespec="seconds")
    now_str = now.isoformat(timespec="seconds")

    if supabase_store.is_supabase_configured():
        return supabase_store.create_session(token, user_id, now_str, expires_at)

    init_auth_db()

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (token, user_id, now_str, expires_at)
            )
        return token
    finally:
        conn.close()


def get_user_by_session(token: str) -> Optional[Dict[str, Any]]:
    """Validate session token and return user profile dict if active."""
    if not token or not token.strip():
        return None

    now_str = datetime.now().isoformat(timespec="seconds")

    if supabase_store.is_supabase_configured():
        return supabase_store.get_user_by_session(token, now_str)

    init_auth_db()

    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            SELECT u.id, u.name, u.email, u.created_at,
                   u.preferred_title, u.preferred_location, u.minimum_salary,
                   u.skills, u.experience, s.expires_at
            FROM sessions s
            JOIN users u ON s.user_id = u.id
            WHERE s.token = ? AND s.expires_at > ?
            """,
            (token.strip(), now_str)
        )
        row = cursor.fetchone()
        if not row:
            return None

        return {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "preferred_title": row["preferred_title"],
            "preferred_location": row["preferred_location"],
            "minimum_salary": row["minimum_salary"],
            "skills": row["skills"],
            "experience": row["experience"],
            "created_at": row["created_at"],
        }
    finally:
        conn.close()


def delete_session(token: str):
    """Delete session token to log out."""
    if not token:
        return
    if supabase_store.is_supabase_configured():
        supabase_store.delete_session(token)
        return
    init_auth_db()
    conn = get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token.strip(),))
    finally:
        conn.close()


def update_user_profile(user_id: int, updates: Dict[str, Any]) -> bool:
    """Update profile preferences for an existing user."""
    allowed_fields = [
        "name", "preferred_title", "preferred_location",
        "minimum_salary", "skills", "experience"
    ]
    fields_to_update = {k: v for k, v in updates.items() if k in allowed_fields}
    if not fields_to_update:
        return False

    if supabase_store.is_supabase_configured():
        return supabase_store.update_user_profile(user_id, fields_to_update)

    init_auth_db()

    set_clauses = [f"{k} = ?" for k in fields_to_update.keys()]
    values = list(fields_to_update.values()) + [user_id]

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                f"UPDATE users SET {', '.join(set_clauses)} WHERE id = ?",
                values
            )
        return True
    finally:
        conn.close()


# Initialize local SQLite database upon import when Supabase is not configured
if not supabase_store.is_supabase_configured():
    init_auth_db()
