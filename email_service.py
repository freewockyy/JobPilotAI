"""
email_service.py

JobPilot AI - Autonomous Confirmation Email Dispatch Service.
Dispatches real confirmation emails to applicants upon successful job submission
via SMTP (Gmail, Outlook, SendGrid, custom SMTP) with graceful local archive fallback.
"""

import os
import smtplib
import json
import re
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, Any, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def get_base_dir() -> Path:
    """Return root storage folder (uses /tmp on Vercel serverless)."""
    return Path("/tmp") if os.getenv("VERCEL") else Path(".")


def get_config_file() -> Path:
    return get_base_dir() / "jobpilot_applications" / "smtp_config.json"


def get_email_archive_dir() -> Path:
    d = get_base_dir() / "jobpilot_applications" / "emails"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_smtp_settings() -> Dict[str, Any]:
    """Load SMTP settings from environment variables or persistent config file."""
    settings = {
        "host": os.getenv("SMTP_HOST", ""),
        "port": int(os.getenv("SMTP_PORT", "587") or "587"),
        "user": os.getenv("SMTP_USER", ""),
        "password": os.getenv("SMTP_PASSWORD", ""),
        "from_name": os.getenv("SMTP_FROM_NAME", "JobPilot AI"),
        "from_email": os.getenv("SMTP_FROM_EMAIL", ""),
        "use_tls": os.getenv("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes"),
        "use_ssl": os.getenv("SMTP_USE_SSL", "false").lower() in ("1", "true", "yes"),
    }

    cfg_file = get_config_file()
    if cfg_file.exists():
        try:
            saved = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k in ["host", "port", "user", "password", "from_name", "from_email", "use_tls", "use_ssl"]:
                    if k in saved and saved[k] is not None and (not settings[k] or k in ("port", "use_tls", "use_ssl")):
                        settings[k] = saved[k]
        except Exception as e:
            print(f"[!] Warning reading SMTP config file: {e}")

    if not settings["from_email"] and settings["user"] and "@" in settings["user"]:
        settings["from_email"] = settings["user"]

    return settings


def save_smtp_settings(
    host: str,
    port: int,
    user: str,
    password: str,
    from_name: str = "JobPilot AI",
    from_email: str = "",
    use_tls: bool = True,
    use_ssl: bool = False
) -> Dict[str, Any]:
    """Persist SMTP configuration to local JSON file for server-wide dispatch."""
    cfg_file = get_config_file()
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "host": host.strip(),
        "port": int(port),
        "user": user.strip(),
        "password": password.strip(),
        "from_name": from_name.strip() or "JobPilot AI",
        "from_email": (from_email.strip() or user.strip()),
        "use_tls": bool(use_tls),
        "use_ssl": bool(use_ssl),
    }
    cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return get_public_smtp_status()


def get_public_smtp_status() -> Dict[str, Any]:
    """Return non-sensitive summary of current SMTP dispatch capabilities."""
    settings = load_smtp_settings()
    is_configured = bool(settings["host"] and settings["user"] and settings["password"])
    masked_user = ""
    if settings["user"]:
        parts = settings["user"].split("@")
        if len(parts) == 2:
            u, domain = parts
            masked_user = (u[:2] + "***@" + domain) if len(u) > 2 else f"*@{domain}"
        else:
            masked_user = settings["user"][:3] + "***"

    return {
        "is_configured": is_configured,
        "host": settings["host"],
        "port": settings["port"],
        "sender": masked_user,
        "from_name": settings["from_name"],
        "use_tls": settings["use_tls"],
        "use_ssl": settings["use_ssl"],
    }


def is_valid_email(email: str) -> bool:
    """Validate email address format."""
    if not email or not isinstance(email, str):
        return False
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()))


def build_confirmation_email_content(submission: Dict[str, Any]) -> tuple[str, str]:
    """Generate both Plain Text and Apple-aesthetic HTML email bodies."""
    submission_id = submission.get("submission_id", "APP-UNKNOWN")
    job_title = submission.get("job_title", "Software Engineering Position")
    company = submission.get("company", "Target Organization")
    location = submission.get("location", "Location Not Specified")
    salary = submission.get("salary")
    salary_str = f"${salary:,} / year" if salary else "Competitive / Commensurate with Experience"
    applicant_name = submission.get("applicant_name", "Valued Candidate")
    applicant_email = submission.get("applicant_email", "")
    match_score = submission.get("match_score", 100)
    created_at = submission.get("created_at") or datetime.now().strftime("%B %d, %Y at %I:%M %p")
    portal_url = submission.get("portal_url", "")
    cover_letter = submission.get("cover_letter", "")

    # Plain Text Version
    text_body = f"""============================================================
JOBPILOT AI - APPLICATION CONFIRMATION RECEIPT
Autonomous Cloud Career Dispatch System
============================================================

Hello {applicant_name},

Great news! Your tailored application has been autonomously dispatched
for the following position:

Position:        {job_title}
Company:         {company}
Location:        {location}
Compensation:    {salary_str}
Match Score:     {match_score}% Compatibility
Confirmation ID: {submission_id}
Submitted On:    {created_at}
Candidate Email: {applicant_email}
{f'Portal Link:     {portal_url}' if portal_url and portal_url.startswith('http') else ''}

------------------------------------------------------------
SUBMITTED COVER LETTER (GENERATED BY GEMINI 2.5 FLASH):
------------------------------------------------------------
{cover_letter}

------------------------------------------------------------
Official Verification Notice:
This submission was automatically packaged and dispatched on your behalf
by JobPilot AI. You can review your paired documents and audit ledger
anytime in the JobPilot AI platform.

Thank you for choosing JobPilot AI to accelerate your career!
"""

    # HTML Version (Apple Minimalist Aesthetic)
    portal_button_html = ""
    if portal_url and portal_url.startswith("http"):
        portal_button_html = f"""
        <div style="text-align: center; margin: 28px 0 20px 0;">
          <a href="{portal_url}" target="_blank" style="display: inline-block; background-color: #0071e3; color: #ffffff; text-decoration: none; font-size: 14px; font-weight: 600; padding: 12px 26px; border-radius: 980px; letter-spacing: -0.01em;">
            View Target Job Posting &rarr;
          </a>
        </div>
        """

    escaped_cl = (
        cover_letter.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )

    html_body = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Application Dispatched - {job_title}</title>
</head>
<body style="margin: 0; padding: 0; background-color: #f5f5f7; font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #1d1d1f; -webkit-font-smoothing: antialiased;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background-color: #f5f5f7; padding: 36px 12px;">
    <tr>
      <td align="center">
        <!-- Container Card -->
        <table role="presentation" width="100%" style="max-width: 620px; background-color: #ffffff; border-radius: 20px; border: 1px solid rgba(0, 0, 0, 0.08); box-shadow: 0 8px 30px rgba(0, 0, 0, 0.04); overflow: hidden;" cellspacing="0" cellpadding="0">
          
          <!-- Top Header -->
          <tr>
            <td style="padding: 28px 36px 20px 36px; border-bottom: 1px solid #f0f0f2;">
              <table width="100%" cellspacing="0" cellpadding="0">
                <tr>
                  <td align="left">
                    <div style="display: inline-block; width: 28px; height: 28px; background-color: #1d1d1f; color: #ffffff; border-radius: 7px; text-align: center; line-height: 28px; font-weight: 700; font-size: 14px; vertical-align: middle;">J</div>
                    <span style="font-size: 17px; font-weight: 600; color: #1d1d1f; vertical-align: middle; margin-left: 8px; letter-spacing: -0.02em;">JobPilot AI</span>
                  </td>
                  <td align="right">
                    <span style="background-color: rgba(52, 199, 89, 0.12); color: #248a3d; font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 12px; border: 1px solid rgba(52, 199, 89, 0.25);">
                      &check; Dispatched
                    </span>
                  </td>
                </tr>
              </table>
            </td>
          </tr>

          <!-- Hero Headline -->
          <tr>
            <td style="padding: 32px 36px 16px 36px;">
              <h1 style="font-size: 24px; font-weight: 700; color: #1d1d1f; margin: 0 0 8px 0; letter-spacing: -0.03em;">
                Application Confirmed.
              </h1>
              <p style="font-size: 15px; line-height: 1.5; color: #86868b; margin: 0;">
                Hi {applicant_name}, your application for <strong style="color: #1d1d1f;">{job_title}</strong> at <strong style="color: #1d1d1f;">{company}</strong> has been successfully packaged and dispatched.
              </p>
            </td>
          </tr>

          <!-- Key Details Card -->
          <tr>
            <td style="padding: 0 36px 24px 36px;">
              <div style="background-color: #fbfbfd; border: 1px solid #e8e8ed; border-radius: 14px; padding: 20px;">
                <table width="100%" cellspacing="0" cellpadding="6" style="font-size: 14px;">
                  <tr>
                    <td style="color: #86868b; width: 38%;">Confirmation ID:</td>
                    <td style="color: #1d1d1f; font-weight: 600; font-family: monospace;">{submission_id}</td>
                  </tr>
                  <tr>
                    <td style="color: #86868b;">Position:</td>
                    <td style="color: #1d1d1f; font-weight: 600;">{job_title}</td>
                  </tr>
                  <tr>
                    <td style="color: #86868b;">Organization:</td>
                    <td style="color: #1d1d1f; font-weight: 600;">{company}</td>
                  </tr>
                  <tr>
                    <td style="color: #86868b;">Location:</td>
                    <td style="color: #1d1d1f;">{location}</td>
                  </tr>
                  <tr>
                    <td style="color: #86868b;">Compensation:</td>
                    <td style="color: #1d1d1f;">{salary_str}</td>
                  </tr>
                  <tr>
                    <td style="color: #86868b;">Match Compatibility:</td>
                    <td style="color: #0071e3; font-weight: 600;">{match_score}% Semantic Fit</td>
                  </tr>
                  <tr>
                    <td style="color: #86868b;">Timestamp:</td>
                    <td style="color: #1d1d1f;">{created_at}</td>
                  </tr>
                </table>
              </div>

              {portal_button_html}
            </td>
          </tr>

          <!-- Cover Letter Preview -->
          <tr>
            <td style="padding: 0 36px 32px 36px;">
              <div style="font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #86868b; margin-bottom: 10px;">
                Paired Cover Letter (Submitted via Gemini 2.5 Flash)
              </div>
              <div style="background-color: #ffffff; border: 1px solid #e8e8ed; border-radius: 12px; padding: 20px; font-size: 13.5px; line-height: 1.7; color: #3a3a3c; box-shadow: inset 0 1px 3px rgba(0,0,0,0.02);">
                {escaped_cl}
              </div>
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="background-color: #fbfbfd; border-top: 1px solid #f0f0f2; padding: 24px 36px; text-align: center;">
              <p style="font-size: 12px; line-height: 1.6; color: #a1a1a6; margin: 0 0 6px 0;">
                Official Autonomous Application Dispatch Receipt &bull; JobPilot AI Career Orchestration
              </p>
              <p style="font-size: 11px; color: #c7c7cc; margin: 0;">
                This automated transmission was dispatched on behalf of {applicant_name} ({applicant_email}).
              </p>
            </td>
          </tr>

        </table>
      </td>
    </tr>
  </table>
</body>
</html>
"""
    return text_body, html_body


def send_application_confirmation_email(submission: Dict[str, Any]) -> Dict[str, Any]:
    """Send real confirmation email to applicant, or safely archive to disk if SMTP not configured."""
    archive_dir = get_email_archive_dir()
    recipient = (submission.get("applicant_email") or "").strip()
    submission_id = submission.get("submission_id", "APP-UNKNOWN")
    job_title = submission.get("job_title", "Position")
    company = submission.get("company", "Company")

    text_body, html_body = build_confirmation_email_content(submission)

    # Always archive copy locally for audit & verification
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", submission_id)
    html_archive_path = archive_dir / f"confirmation_{safe_id}.html"
    text_archive_path = archive_dir / f"confirmation_{safe_id}.txt"
    try:
        html_archive_path.write_text(html_body, encoding="utf-8")
        text_archive_path.write_text(text_body, encoding="utf-8")
    except Exception as e:
        print(f"[!] Warning archiving confirmation email: {e}")

    if not is_valid_email(recipient):
        return {
            "status": "skipped",
            "reason": "invalid_or_missing_email",
            "recipient": recipient,
            "archive_file": str(html_archive_path),
            "message": f"Applicant email '{recipient}' is missing or invalid; email archived locally."
        }

    settings = load_smtp_settings()
    host = settings.get("host")
    user = settings.get("user")
    password = settings.get("password")
    port = settings.get("port", 587)
    from_email = settings.get("from_email") or user
    from_name = settings.get("from_name", "JobPilot AI")

    # If SMTP is not configured, record as simulated/saved locally
    if not (host and user and password):
        return {
            "status": "archived_local",
            "recipient": recipient,
            "archive_file": str(html_archive_path),
            "smtp_configured": False,
            "message": (
                f"Confirmation email prepared for {recipient} and saved locally to {html_archive_path.name}. "
                "To deliver live emails, set SMTP_HOST, SMTP_USER, and SMTP_PASSWORD in environment or settings."
            )
        }

    # Construct MIME message
    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Application Dispatched: {job_title} at {company} [Ref: {submission_id}]"
    msg["From"] = f"{from_name} <{from_email}>"
    msg["To"] = recipient
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    # Attempt live SMTP transmission
    try:
        if settings.get("use_ssl") or port == 465:
            server = smtplib.SMTP_SSL(host, port, timeout=15)
        else:
            server = smtplib.SMTP(host, port, timeout=15)
            server.ehlo()
            if settings.get("use_tls", True):
                server.starttls()
                server.ehlo()

        server.login(user, password)
        server.send_message(msg)
        server.quit()

        return {
            "status": "sent",
            "recipient": recipient,
            "submission_id": submission_id,
            "smtp_host": host,
            "archive_file": str(html_archive_path),
            "message": f"Confirmation email successfully delivered to {recipient} via {host}:{port}."
        }
    except Exception as err:
        print(f"[!] SMTP Error delivering confirmation to {recipient}: {err}")
        return {
            "status": "delivery_failed",
            "recipient": recipient,
            "submission_id": submission_id,
            "error": str(err),
            "archive_file": str(html_archive_path),
            "message": f"SMTP delivery failed: {err}. Email copy safely archived to {html_archive_path.name}."
        }


def send_test_email(recipient: str) -> Dict[str, Any]:
    """Send a test confirmation email to verify user's SMTP setup."""
    mock_submission = {
        "submission_id": f"TEST-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        "job_title": "Software Engineer (Verification Test)",
        "company": "JobPilot AI Cloud Verification",
        "location": "Baltimore, MD (Remote)",
        "salary": 115000,
        "applicant_name": "JobPilot AI User",
        "applicant_email": recipient,
        "match_score": 98,
        "created_at": datetime.now().strftime("%B %d, %Y at %I:%M %p"),
        "portal_url": "https://example.com/jobpilot-test",
        "cover_letter": (
            "Dear Hiring Manager,\n\n"
            "This is a verified test transmission confirming that your JobPilot AI "
            "email delivery system is active, correctly configured, and delivering confirmation "
            "receipts directly to your inbox.\n\n"
            "Sincerely,\nJobPilot AI Career Orchestration"
        )
    }
    return send_application_confirmation_email(mock_submission)
