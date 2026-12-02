"""
supabase_store.py

JobPilot AI - Supabase Persistent Storage Layer (PostgREST over HTTPS).
Stores user login accounts, persistent sessions, submitted job applications,
official receipts, and full generated cover letters in Supabase PostgreSQL.

Uses lightweight `requests` against Supabase REST API so Vercel serverless
deployments remain fast and dependency-light. Gracefully reports unconfigured
when SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY are not set so local SQLite/JSON
fallback remains seamless.
"""

import os
import re
from typing import Optional, Dict, Any, List
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


USERS_TABLE = "jobpilot_users"
SESSIONS_TABLE = "jobpilot_sessions"
APPLICATIONS_TABLE = "jobpilot_applications"


class SupabaseError(RuntimeError):
    """Raised when a Supabase REST operation fails unexpectedly."""


def _get_config() -> tuple[str, str]:
    """Return (supabase_url, service_key) from environment variables."""
    url = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
    key = (
        os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        or os.getenv("SUPABASE_SECRET_KEY")
        or os.getenv("SUPABASE_KEY")
        or os.getenv("SUPABASE_ANON_KEY")
        or ""
    ).strip()
    return url, key


def is_supabase_configured() -> bool:
    """Return True when Supabase URL and API key are configured."""
    url, key = _get_config()
    return bool(url and key and url.startswith(("http://", "https://")))


def _headers(prefer: str = "return=representation") -> Dict[str, str]:
    _, key = _get_config()
    hdrs = {
        "apikey": key,
        "Content-Type": "application/json",
    }
    # Legacy Supabase JWT keys (eyJ...) also use Authorization: Bearer;
    # new opaque keys (sb_secret_... / sb_publishable_...) are passed via apikey only.
    if key.startswith("eyJ"):
        hdrs["Authorization"] = f"Bearer {key}"
    if prefer:
        hdrs["Prefer"] = prefer
    return hdrs


def _request(
    method: str,
    table: str,
    params: Optional[Dict[str, str]] = None,
    json_body: Any = None,
    prefer: str = "return=representation",
    timeout: float = 8.0,
) -> requests.Response:
    url, _ = _get_config()
    endpoint = f"{url}/rest/v1/{table}"
    resp = requests.request(
        method=method.upper(),
        url=endpoint,
        headers=_headers(prefer),
        params=params,
        json=json_body,
        timeout=timeout,
    )
    return resp


# ==================== USER & SESSION STORAGE ====================

def create_user(user_row: Dict[str, Any]) -> Dict[str, Any]:
    """Insert a user record into `jobpilot_users`. Raises ValueError on duplicate email."""
    resp = _request("POST", USERS_TABLE, json_body=user_row)
    if resp.status_code in (200, 201):
        rows = resp.json()
        return rows[0] if isinstance(rows, list) and rows else user_row
    if resp.status_code == 409 or "23505" in resp.text or "duplicate key" in resp.text.lower():
        raise ValueError(f"An account with email '{user_row.get('email', '')}' already exists.")
    raise SupabaseError(f"Supabase create_user failed ({resp.status_code}): {resp.text[:300]}")


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Fetch full user record (including hash/salt for auth verification) by lowercase email."""
    clean = email.strip().lower()
    resp = _request(
        "GET",
        USERS_TABLE,
        params={"email": f"eq.{clean}", "limit": "1"},
        prefer="",
    )
    if resp.status_code == 200:
        rows = resp.json()
        return rows[0] if rows else None
    raise SupabaseError(f"Supabase get_user_by_email failed ({resp.status_code}): {resp.text[:300]}")


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch public user profile by user ID."""
    resp = _request(
        "GET",
        USERS_TABLE,
        params={
            "id": f"eq.{int(user_id)}",
            "select": "id,name,email,created_at,preferred_title,preferred_location,minimum_salary,skills,experience",
            "limit": "1",
        },
        prefer="",
    )
    if resp.status_code == 200:
        rows = resp.json()
        return rows[0] if rows else None
    raise SupabaseError(f"Supabase get_user_by_id failed ({resp.status_code}): {resp.text[:300]}")


def update_user_profile(user_id: int, updates: Dict[str, Any]) -> bool:
    """Patch user profile preferences in `jobpilot_users`."""
    if not updates:
        return False
    resp = _request(
        "PATCH",
        USERS_TABLE,
        params={"id": f"eq.{int(user_id)}"},
        json_body=updates,
    )
    if resp.status_code in (200, 204):
        return True
    raise SupabaseError(f"Supabase update_user_profile failed ({resp.status_code}): {resp.text[:300]}")


def create_session(token: str, user_id: int, created_at: str, expires_at: str) -> str:
    """Persist a session token row in `jobpilot_sessions`."""
    payload = {
        "token": token,
        "user_id": int(user_id),
        "created_at": created_at,
        "expires_at": expires_at,
    }
    resp = _request("POST", SESSIONS_TABLE, json_body=payload)
    if resp.status_code in (200, 201):
        return token
    raise SupabaseError(f"Supabase create_session failed ({resp.status_code}): {resp.text[:300]}")


def get_user_by_session(token: str, now_iso: str) -> Optional[Dict[str, Any]]:
    """Look up active session token and return the associated public user profile."""
    clean_tok = token.strip()
    resp = _request(
        "GET",
        SESSIONS_TABLE,
        params={
            "token": f"eq.{clean_tok}",
            "expires_at": f"gt.{now_iso}",
            "select": "token,user_id,expires_at",
            "limit": "1",
        },
        prefer="",
    )
    if resp.status_code != 200:
        raise SupabaseError(f"Supabase get_user_by_session failed ({resp.status_code}): {resp.text[:300]}")
    rows = resp.json()
    if not rows:
        return None
    uid = rows[0].get("user_id")
    if uid is None:
        return None
    return get_user_by_id(int(uid))


def delete_session(token: str):
    """Remove session token row on logout."""
    if not token:
        return
    _request("DELETE", SESSIONS_TABLE, params={"token": f"eq.{token.strip()}"}, prefer="")


# ==================== APPLICATIONS & COVER LETTERS STORAGE ====================

def save_application(
    submission_record: Dict[str, Any],
    cover_letter_text: str,
    receipt_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Persist an application submission and its full cover letter in `jobpilot_applications`."""
    payload = {
        "submission_id": submission_record.get("submission_id"),
        "user_id": submission_record.get("user_id"),
        "account_email": (submission_record.get("account_email") or "").strip().lower() or None,
        "applicant_name": submission_record.get("applicant_name") or "",
        "applicant_email": submission_record.get("applicant_email") or "",
        "job_id": str(submission_record.get("job_id") or ""),
        "job_title": submission_record.get("job_title") or "",
        "company": submission_record.get("company") or "",
        "location": submission_record.get("location") or "",
        "salary": int(submission_record.get("salary") or 0),
        "skills": submission_record.get("skills") or [],
        "experience": submission_record.get("experience") or "",
        "match_score": int(submission_record.get("match_score") or 0),
        "portal_url": submission_record.get("portal_url") or "",
        "status": submission_record.get("status") or "SUBMITTED - Auto-Applied by JobPilot AI",
        "submission_channel": submission_record.get("submission_channel") or "",
        "cover_letter_text": cover_letter_text or "",
        "cover_letter_file": submission_record.get("cover_letter_file") or "",
        "receipt_file": submission_record.get("receipt_file") or "",
        "receipt_data": receipt_data or {},
        "email_dispatch": submission_record.get("email_dispatch") or {},
        "created_at": submission_record.get("created_at") or "",
    }
    resp = _request("POST", APPLICATIONS_TABLE, json_body=payload)
    if resp.status_code in (200, 201):
        rows = resp.json()
        return rows[0] if isinstance(rows, list) and rows else payload
    raise SupabaseError(f"Supabase save_application failed ({resp.status_code}): {resp.text[:300]}")


def _row_to_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a Supabase `jobpilot_applications` row into the app's standard record dict."""
    return {
        "submission_id": row.get("submission_id"),
        "created_at": row.get("created_at"),
        "job_id": row.get("job_id"),
        "job_title": row.get("job_title"),
        "company": row.get("company"),
        "location": row.get("location"),
        "salary": row.get("salary"),
        "applicant_name": row.get("applicant_name"),
        "applicant_email": row.get("applicant_email"),
        "user_id": row.get("user_id"),
        "account_email": row.get("account_email") or "",
        "skills": row.get("skills") or [],
        "experience": row.get("experience") or "",
        "match_score": row.get("match_score"),
        "portal_url": row.get("portal_url"),
        "status": row.get("status"),
        "submission_channel": row.get("submission_channel"),
        "cover_letter_file": row.get("cover_letter_file") or "",
        "receipt_file": row.get("receipt_file") or "",
        "email_dispatch": row.get("email_dispatch") or {},
        "cover_letter_text": row.get("cover_letter_text") or "",
    }


def _escape_like(val: str) -> str:
    """Escape LIKE/ILIKE wildcards (% and _) for safe case-insensitive PostgREST matching."""
    return val.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def list_applications(
    user: Optional[Dict[str, Any]] = None,
    email: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve applications paired with cover letters from Supabase, scoped cohesively."""
    params: Dict[str, str] = {"order": "created_at.desc,id.desc"}

    if user is not None:
        uid = int(user["id"])
        u_email = (user.get("email") or "").strip().lower()
        escaped_email = _escape_like(u_email)
        params["or"] = (
            f"(user_id.eq.{uid},"
            f"account_email.eq.{u_email},"
            f"and(user_id.is.null,account_email.is.null,applicant_email.ilike.{escaped_email}))"
        )
    elif email and email.strip():
        params["applicant_email"] = f"ilike.{_escape_like(email.strip().lower())}"
    else:
        # Logged-out guest view: only unowned guest rows
        params["user_id"] = "is.null"
        params["account_email"] = "is.null"

    resp = _request("GET", APPLICATIONS_TABLE, params=params, prefer="")
    if resp.status_code == 200:
        return [_row_to_record(r) for r in resp.json()]
    raise SupabaseError(f"Supabase list_applications failed ({resp.status_code}): {resp.text[:300]}")


def get_application_by_submission_id(submission_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a single application + cover letter by confirmation code."""
    resp = _request(
        "GET",
        APPLICATIONS_TABLE,
        params={"submission_id": f"eq.{submission_id}", "limit": "1"},
        prefer="",
    )
    if resp.status_code == 200:
        rows = resp.json()
        return _row_to_record(rows[0]) if rows else None
    raise SupabaseError(f"Supabase get_application failed ({resp.status_code}): {resp.text[:300]}")


def claim_applications(user: Dict[str, Any], submission_ids: Optional[List[str]] = None) -> int:
    """Attach unowned guest applications (by submission_id or matching email) to a logged-in user."""
    uid = int(user["id"])
    u_email = (user.get("email") or "").strip().lower()
    claim_ids = [
        sid.strip()
        for sid in (submission_ids or [])
        if sid and re.match(r"^[A-Za-z0-9_-]+$", sid.strip())
    ]

    or_parts = []
    if claim_ids:
        quoted = ",".join(claim_ids)
        or_parts.append(f"submission_id.in.({quoted})")
    if u_email:
        or_parts.append(f"applicant_email.ilike.{_escape_like(u_email)}")
    if not or_parts:
        return 0

    params = {
        "user_id": "is.null",
        "account_email": "is.null",
        "or": f"({','.join(or_parts)})",
    }
    resp = _request(
        "PATCH",
        APPLICATIONS_TABLE,
        params=params,
        json_body={"user_id": uid, "account_email": u_email},
    )
    if resp.status_code in (200, 204):
        try:
            rows = resp.json()
            return len(rows) if isinstance(rows, list) else 0
        except Exception:
            return 0
    raise SupabaseError(f"Supabase claim_applications failed ({resp.status_code}): {resp.text[:300]}")
