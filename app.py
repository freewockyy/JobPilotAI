"""
app.py

JobPilot AI - Cloud-Native Generative AI Web Application.
Minimalist Apple-aesthetic UI with real-time web job search,
resume/CV parsing (PDF/DOCX/TXT) via Gemini 2.5 Flash on Vertex AI,
autonomous application dispatch, and a dedicated applications & paired cover letter view.
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Header
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from job_search_agent import JobSearchAgent
from job_match_agent import JobMatchAgent
from application_agent import ApplicationAgent
from resume_parser import parse_resume_content
import auth
import email_service
import supabase_store
from email_service import send_application_confirmation_email, send_test_email


def get_output_folder() -> Path:
    """Return storage folder for application artifacts, using /tmp on Vercel."""
    base = Path("/tmp") if os.getenv("VERCEL") else Path(".")
    p = base / "jobpilot_applications"
    p.mkdir(parents=True, exist_ok=True)
    return p


# Configure Google Cloud credentials from Environment Variable if present (Cloud / Vercel deployment)
_creds_json = (
    os.getenv("GOOGLE_CREDENTIALS_JSON") or
    os.getenv("GCP_SERVICE_ACCOUNT_JSON") or
    os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
)
if _creds_json and not os.path.exists("service_account.json"):
    try:
        _tmp_creds = Path("/tmp") / "service_account.json"
        _tmp_creds.parent.mkdir(parents=True, exist_ok=True)
        _tmp_creds.write_text(_creds_json, encoding="utf-8")
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(_tmp_creds)
    except Exception as _e:
        print(f"[!] Notice initializing credentials from env var: {_e}")


# Initialize default demo user account
try:
    auth.create_user(
        name="FirstName LastName",
        email="demo@example.com",
        password="secret123",
        preferred_title="Software Engineer",
        preferred_location="Baltimore, MD",
        minimum_salary=75000,
        skills="Python, SQL, Git, Docker",
        experience="B.S. in Computer Science with software development project experience"
    )
except Exception:
    pass


app = FastAPI(
    title="JobPilot AI",
    description="Autonomous Generative AI Job Discovery & Application System"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

search_agent = JobSearchAgent()
match_agent = JobMatchAgent()
app_agent = ApplicationAgent()


class SearchApplyRequest(BaseModel):
    applicant_name: str = Field(default="Valued Applicant")
    applicant_email: str = Field(default="")
    job_title: str = Field(default="Software Engineer")
    preferred_location: str = Field(default="Remote")
    minimum_salary: int = Field(default=75000)
    user_skills: List[str] = Field(default_factory=lambda: ["Python", "Problem Solving"])
    experience: str = Field(default="")
    auto_apply_threshold: int = Field(default=80)
    token: Optional[str] = Field(default=None)


class ApplySingleRequest(BaseModel):
    job: Dict[str, Any]
    applicant_name: str
    applicant_email: str = Field(default="")
    user_skills: List[str]
    experience: str = ""
    match_score: int = 100
    token: Optional[str] = Field(default=None)


class SignUpRequest(BaseModel):
    name: str
    email: str
    password: str
    preferred_title: Optional[str] = "Software Engineer"
    preferred_location: Optional[str] = "Baltimore, MD"
    minimum_salary: Optional[int] = 75000
    skills: Optional[str] = "Python, SQL, Git, Docker"
    experience: Optional[str] = ""
    claim_submission_ids: List[str] = Field(default_factory=list)


class LoginRequest(BaseModel):
    email: str
    password: str
    claim_submission_ids: List[str] = Field(default_factory=list)


class ClaimApplicationsRequest(BaseModel):
    submission_ids: List[str] = Field(default_factory=list)


class ProfileUpdateRequest(BaseModel):
    name: Optional[str] = None
    preferred_title: Optional[str] = None
    preferred_location: Optional[str] = None
    minimum_salary: Optional[int] = None
    skills: Optional[str] = None
    experience: Optional[str] = None


class SMTPConfigRequest(BaseModel):
    host: str
    port: int = 587
    user: str
    password: str
    from_name: str = "JobPilot AI"
    from_email: Optional[str] = ""
    use_tls: bool = True
    use_ssl: bool = False


class TestEmailRequest(BaseModel):
    recipient: str


HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>JobPilot AI — Autonomous Career Platform</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #f5f5f7;
      --bg-gradient: radial-gradient(1100px 620px at 12% -8%, rgba(0, 113, 227, 0.08), transparent 62%),
                     radial-gradient(900px 540px at 88% 4%, rgba(130, 140, 160, 0.12), transparent 60%);
      --surface: rgba(255, 255, 255, 0.74);
      --surface-solid: #ffffff;
      --surface-subtle: rgba(242, 242, 247, 0.78);
      --surface-subtle-hover: rgba(232, 232, 237, 0.92);
      --nav-bg: rgba(255, 255, 255, 0.72);
      --pill-active-bg: rgba(255, 255, 255, 0.95);
      --border: rgba(0, 0, 0, 0.08);
      --border-strong: rgba(0, 0, 0, 0.14);
      --border-focus: #0071e3;
      --glass-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.85);
      --text-primary: #1d1d1f;
      --text-secondary: #6e6e73;
      --text-tertiary: #8e8e93;
      --doc-text: #2c2c2e;
      --accent: #0071e3;
      --accent-hover: #0077ed;
      --accent-soft: rgba(0, 113, 227, 0.10);
      --success: #34c759;
      --success-bg: rgba(52, 199, 89, 0.12);
      --success-text: #1e7e34;
      --warning: #ff9f0a;
      --warning-bg: rgba(255, 159, 10, 0.13);
      --warning-text: #b25e00;
      --danger-bg: rgba(255, 59, 48, 0.11);
      --danger-text: #c62828;
      --card-shadow: 0 8px 28px rgba(0, 0, 0, 0.045);
      --card-shadow-hover: 0 14px 36px rgba(0, 0, 0, 0.08);
      --input-bg: rgba(255, 255, 255, 0.85);
      --thumb-bg: #ffffff;
    }

    [data-theme="dark"] {
      --bg: #0b0b0e;
      --bg-gradient: radial-gradient(1000px 580px at 14% -6%, rgba(10, 132, 255, 0.13), transparent 60%),
                     radial-gradient(880px 520px at 88% 8%, rgba(160, 168, 185, 0.09), transparent 58%);
      --surface: rgba(28, 28, 32, 0.68);
      --surface-solid: #1c1c20;
      --surface-subtle: rgba(44, 44, 50, 0.72);
      --surface-subtle-hover: rgba(58, 58, 66, 0.88);
      --nav-bg: rgba(20, 20, 24, 0.72);
      --pill-active-bg: rgba(255, 255, 255, 0.14);
      --border: rgba(255, 255, 255, 0.11);
      --border-strong: rgba(255, 255, 255, 0.22);
      --border-focus: #0a84ff;
      --glass-highlight: inset 0 1px 0 rgba(255, 255, 255, 0.09);
      --text-primary: #f5f5f7;
      --text-secondary: #a1a1a6;
      --text-tertiary: #6e6e73;
      --doc-text: #e5e5ea;
      --accent: #0a84ff;
      --accent-hover: #2d96ff;
      --accent-soft: rgba(10, 132, 255, 0.18);
      --success: #30d158;
      --success-bg: rgba(48, 209, 88, 0.16);
      --success-text: #4ade80;
      --warning: #ff9f0a;
      --warning-bg: rgba(255, 159, 10, 0.16);
      --warning-text: #ffb340;
      --danger-bg: rgba(255, 69, 58, 0.16);
      --danger-text: #ff6961;
      --card-shadow: 0 10px 32px rgba(0, 0, 0, 0.35);
      --card-shadow-hover: 0 18px 44px rgba(0, 0, 0, 0.48);
      --input-bg: rgba(38, 38, 44, 0.78);
      --thumb-bg: #f5f5f7;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", sans-serif;
      background-color: var(--bg);
      background-image: var(--bg-gradient);
      background-attachment: fixed;
      color: var(--text-primary);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
      transition: background-color 0.25s ease, color 0.2s ease;
    }

    /* Apple-style Frosted Glass Nav */
    nav {
      position: sticky;
      top: 0;
      z-index: 100;
      background: var(--nav-bg);
      backdrop-filter: blur(24px) saturate(180%);
      -webkit-backdrop-filter: blur(24px) saturate(180%);
      border-bottom: 1px solid var(--border);
      box-shadow: var(--glass-highlight);
      padding: 0.85rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      transition: background-color 0.25s ease, border-color 0.2s ease;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.65rem;
      text-decoration: none;
      color: var(--text-primary);
      font-weight: 600;
      font-size: 1.15rem;
      letter-spacing: -0.02em;
    }

    .brand-icon {
      width: 28px;
      height: 28px;
      background: var(--text-primary);
      color: var(--bg);
      border-radius: 7px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 0.85rem;
      font-weight: 700;
    }

    .nav-tabs {
      display: flex;
      background: var(--surface-subtle);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border-radius: 12px;
      padding: 3px;
      gap: 3px;
      border: 1px solid var(--border);
      box-shadow: var(--glass-highlight);
    }

    .tab-btn {
      background: transparent;
      border: none;
      padding: 0.45rem 1rem;
      font-size: 0.85rem;
      font-weight: 500;
      border-radius: 9px;
      color: var(--text-secondary);
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.45rem;
      transition: all 0.15s ease;
      font-family: inherit;
    }

    .tab-btn:hover {
      color: var(--text-primary);
    }

    .tab-btn.active {
      background: var(--pill-active-bg);
      color: var(--text-primary);
      font-weight: 600;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    }

    .tab-badge {
      background: var(--accent-soft);
      color: var(--accent);
      font-size: 0.72rem;
      padding: 0.1rem 0.45rem;
      border-radius: 10px;
      font-weight: 600;
    }

    .tab-badge.green {
      background: var(--success-bg);
      color: var(--success-text);
    }

    .tag-pill {
      font-size: 0.72rem;
      font-weight: 500;
      padding: 0.2rem 0.6rem;
      background: var(--surface-subtle);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      border-radius: 12px;
      color: var(--text-secondary);
      border: 1px solid var(--border);
    }

    .theme-toggle-btn {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      background: var(--surface-subtle);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      box-shadow: var(--glass-highlight);
      color: var(--text-primary);
      padding: 0.38rem 0.75rem;
      border-radius: 980px;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
      font-family: inherit;
      transition: all 0.15s ease;
    }

    .theme-toggle-btn:hover {
      background: var(--surface-subtle-hover);
      border-color: var(--border-strong);
    }

    .nav-actions {
      display: flex;
      gap: 1rem;
      align-items: center;
    }

    .nav-link {
      color: var(--text-secondary);
      text-decoration: none;
      font-size: 0.85rem;
      font-weight: 500;
      transition: color 0.15s ease;
      cursor: pointer;
    }

    .nav-link:hover {
      color: var(--text-primary);
    }

    /* Container */
    .container {
      max-width: 1220px;
      margin: 0 auto;
      padding: 2rem 1.5rem 4rem 1.5rem;
    }

    /* Hero */
    .hero {
      text-align: center;
      margin-bottom: 2.5rem;
    }

    .hero h1 {
      font-size: 2.6rem;
      font-weight: 700;
      letter-spacing: -0.035em;
      color: var(--text-primary);
      margin-bottom: 0.45rem;
    }

    .hero p {
      font-size: 1.1rem;
      color: var(--text-secondary);
      max-width: 640px;
      margin: 0 auto;
      font-weight: 400;
    }

    /* Tab Panes */
    .tab-pane {
      display: none;
    }

    .tab-pane.active {
      display: block;
    }

    /* Grid Layout */
    .layout-grid {
      display: grid;
      grid-template-columns: 410px 1fr;
      gap: 2rem;
      align-items: start;
    }

    @media (max-width: 960px) {
      .layout-grid {
        grid-template-columns: 1fr;
      }
    }

    /* Frosted Glass Card Styling */
    .card {
      background: var(--surface);
      backdrop-filter: blur(22px) saturate(180%);
      -webkit-backdrop-filter: blur(22px) saturate(180%);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 1.75rem;
      box-shadow: var(--glass-highlight), var(--card-shadow);
      transition: transform 0.2s ease, box-shadow 0.2s ease, background-color 0.25s ease;
    }

    .card-title {
      font-size: 1.1rem;
      font-weight: 600;
      letter-spacing: -0.015em;
      margin-bottom: 1.25rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    /* Resume Upload Dropzone */
    .upload-zone {
      border: 1.5px dashed var(--border-strong);
      border-radius: 16px;
      padding: 1.25rem 1rem;
      text-align: center;
      background: var(--surface-subtle);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      cursor: pointer;
      transition: all 0.2s ease;
      margin-bottom: 1.25rem;
      position: relative;
    }

    .upload-zone:hover, .upload-zone.dragover {
      border-color: var(--accent);
      background: var(--accent-soft);
    }

    .upload-icon {
      width: 36px;
      height: 36px;
      margin: 0 auto 0.45rem auto;
      color: var(--accent);
      display: flex;
      align-items: center;
      justify-content: center;
      background: var(--accent-soft);
      border-radius: 50%;
    }

    .upload-title {
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text-primary);
      margin-bottom: 0.2rem;
    }

    .upload-sub {
      font-size: 0.75rem;
      color: var(--text-secondary);
    }

    .upload-status {
      margin-top: 0.75rem;
      display: none;
      padding: 0.5rem 0.75rem;
      border-radius: 10px;
      font-size: 0.8rem;
      font-weight: 500;
    }

    .upload-status.parsing {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 0.5rem;
      background: var(--accent-soft);
      color: var(--accent);
    }

    .upload-status.success {
      display: block;
      background: var(--success-bg);
      color: var(--success-text);
      border: 1px solid rgba(52, 199, 89, 0.25);
    }

    /* Form Inputs */
    .form-group {
      margin-bottom: 1.1rem;
    }

    .form-label {
      display: block;
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--text-secondary);
      margin-bottom: 0.4rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .form-input, .form-textarea {
      width: 100%;
      padding: 0.75rem 0.9rem;
      border: 1px solid var(--border);
      border-radius: 12px;
      font-size: 0.92rem;
      color: var(--text-primary);
      background: var(--input-bg);
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.2s ease;
      font-family: inherit;
    }

    .form-input:focus, .form-textarea:focus {
      border-color: var(--border-focus);
      box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.15);
    }

    .form-textarea {
      resize: vertical;
      min-height: 75px;
    }

    .skills-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 0.4rem;
      margin-top: 0.45rem;
    }

    .skill-chip {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      color: var(--text-primary);
      padding: 0.2rem 0.55rem;
      border-radius: 8px;
      font-size: 0.75rem;
      font-weight: 500;
    }

    /* Slider Group */
    .slider-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.4rem;
    }

    .slider-val {
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--accent);
    }

    input[type=range] {
      width: 100%;
      height: 6px;
      border-radius: 3px;
      background: var(--surface-subtle);
      outline: none;
      -webkit-appearance: none;
    }

    input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 20px;
      height: 20px;
      border-radius: 50%;
      background: var(--thumb-bg);
      border: 1px solid var(--border-strong);
      box-shadow: 0 2px 6px rgba(0,0,0,0.2);
      cursor: pointer;
      transition: transform 0.1s ease;
    }

    input[type=range]::-webkit-slider-thumb:hover {
      transform: scale(1.1);
    }

    /* Apple Blue Action Button */
    .btn-primary {
      width: 100%;
      background: var(--accent);
      color: #ffffff;
      border: none;
      border-radius: 12px;
      padding: 0.85rem 1.25rem;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 0.5rem;
      transition: background 0.15s ease, transform 0.1s ease;
      box-shadow: 0 4px 12px rgba(0, 113, 227, 0.25);
    }

    .btn-primary:hover {
      background: var(--accent-hover);
      transform: translateY(-1px);
    }

    .btn-primary:active {
      transform: translateY(0);
    }

    .btn-primary:disabled {
      opacity: 0.6;
      cursor: not-allowed;
      transform: none;
    }

    /* Results Header */
    .results-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1.25rem;
    }

    .results-count {
      font-size: 0.95rem;
      color: var(--text-secondary);
      font-weight: 500;
    }

    /* Job Card */
    .job-card {
      background: var(--surface);
      backdrop-filter: blur(22px) saturate(180%);
      -webkit-backdrop-filter: blur(22px) saturate(180%);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 1.5rem;
      margin-bottom: 1.25rem;
      box-shadow: var(--glass-highlight), var(--card-shadow);
      transition: box-shadow 0.2s ease, transform 0.2s ease, background-color 0.25s ease;
    }

    .job-card:hover {
      box-shadow: var(--glass-highlight), var(--card-shadow-hover);
      transform: translateY(-2px);
    }

    .job-card.auto-applied {
      border-left: 4px solid var(--success);
    }

    .job-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
      margin-bottom: 0.5rem;
    }

    .job-title {
      font-size: 1.25rem;
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }

    .job-company {
      font-size: 0.95rem;
      color: var(--text-secondary);
      margin-bottom: 0.75rem;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }

    .score-badge {
      font-size: 0.8rem;
      font-weight: 700;
      padding: 0.35rem 0.75rem;
      border-radius: 20px;
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
      white-space: nowrap;
    }

    .badge-auto {
      background: var(--success-bg);
      color: var(--success-text);
      border: 1px solid rgba(52, 199, 89, 0.25);
    }

    .badge-review {
      background: var(--surface-subtle);
      color: var(--text-secondary);
      border: 1px solid var(--border);
    }

    .job-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      margin-bottom: 0.9rem;
    }

    .meta-chip {
      font-size: 0.82rem;
      color: var(--text-secondary);
      background: var(--surface-subtle);
      padding: 0.25rem 0.65rem;
      border-radius: 8px;
      border: 1px solid var(--border);
    }

    .meta-chip.salary {
      font-weight: 600;
      color: var(--text-primary);
    }

    .reasoning-box {
      background: var(--surface-subtle);
      border-radius: 12px;
      padding: 0.9rem 1.1rem;
      margin: 1rem 0;
      font-size: 0.88rem;
      border: 1px solid var(--border);
    }

    .reasoning-title {
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-secondary);
      margin-bottom: 0.4rem;
    }

    .reasoning-list {
      list-style-type: disc;
      padding-left: 1.25rem;
      color: var(--text-primary);
    }

    .reasoning-list li {
      margin-bottom: 0.3rem;
    }

    .job-actions {
      display: flex;
      gap: 0.75rem;
      align-items: center;
      margin-top: 1rem;
      padding-top: 0.85rem;
      border-top: 1px solid var(--border);
      flex-wrap: wrap;
    }

    .btn-secondary {
      background: var(--surface-subtle);
      color: var(--text-primary);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 0.5rem 0.9rem;
      font-size: 0.85rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }

    .btn-secondary:hover {
      background: var(--surface-subtle-hover);
      border-color: var(--border-strong);
    }

    .btn-receipt {
      background: var(--success-bg);
      color: var(--success-text);
      border-color: rgba(52, 199, 89, 0.3);
      font-weight: 600;
    }

    .btn-receipt:hover {
      background: rgba(52, 199, 89, 0.2);
    }

    /* Applications & Cover Letter View Styles */
    .app-ledger-layout {
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 1.75rem;
      align-items: start;
    }

    @media (max-width: 960px) {
      .app-ledger-layout {
        grid-template-columns: 1fr;
      }
    }

    .app-list-container {
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      max-height: 75vh;
      overflow-y: auto;
      padding-right: 0.35rem;
    }

    .app-item-card {
      background: var(--surface);
      backdrop-filter: blur(18px) saturate(160%);
      -webkit-backdrop-filter: blur(18px) saturate(160%);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.15rem;
      cursor: pointer;
      box-shadow: var(--glass-highlight);
      transition: all 0.15s ease;
    }

    .app-item-card:hover {
      background: var(--surface-subtle);
      border-color: var(--border-strong);
    }

    .app-item-card.selected {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px var(--accent-soft), var(--glass-highlight);
      background: var(--surface-solid);
    }

    .app-item-title {
      font-size: 0.98rem;
      font-weight: 600;
      color: var(--text-primary);
      margin-bottom: 0.2rem;
    }

    .app-item-company {
      font-size: 0.82rem;
      color: var(--text-secondary);
      margin-bottom: 0.5rem;
    }

    .app-item-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.75rem;
      color: var(--text-tertiary);
    }

    /* Paper Cover Letter Document */
    .document-card {
      background: var(--surface);
      backdrop-filter: blur(22px) saturate(180%);
      -webkit-backdrop-filter: blur(22px) saturate(180%);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 2.25rem 2.5rem;
      box-shadow: var(--glass-highlight), var(--card-shadow);
      min-height: 600px;
      position: sticky;
      top: 85px;
    }

    .doc-header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 1.25rem;
      margin-bottom: 1.5rem;
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
    }

    .doc-company {
      font-size: 1.35rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }

    .doc-position {
      font-size: 0.95rem;
      color: var(--text-secondary);
      margin-top: 0.2rem;
    }

    .doc-toolbar {
      display: flex;
      gap: 0.5rem;
    }

    .doc-body {
      white-space: pre-wrap;
      font-family: inherit;
      line-height: 1.7;
      color: var(--doc-text);
      font-size: 0.95rem;
    }

    .doc-meta-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      background: var(--surface-subtle);
      padding: 0.35rem 0.75rem;
      border-radius: 20px;
      font-size: 0.78rem;
      color: var(--text-secondary);
      border: 1px solid var(--border);
      margin-top: 1.25rem;
    }

    /* Modal Backdrop & Sheet */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.4);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      z-index: 1000;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 1.5rem;
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.2s ease;
    }

    .modal-backdrop.open {
      opacity: 1;
      pointer-events: auto;
    }

    .modal-sheet {
      background: var(--surface-solid);
      border: 1px solid var(--border);
      border-radius: 20px;
      width: 100%;
      max-width: 650px;
      max-height: 85vh;
      overflow-y: auto;
      padding: 2rem;
      box-shadow: var(--glass-highlight), 0 24px 54px rgba(0, 0, 0, 0.32);
      transform: scale(0.96);
      transition: transform 0.2s ease;
    }

    .modal-backdrop.open .modal-sheet {
      transform: scale(1);
    }

    .modal-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1.5rem;
    }

    .modal-close {
      background: var(--surface-subtle);
      border: none;
      width: 32px;
      height: 32px;
      border-radius: 50%;
      font-size: 1.1rem;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
      color: var(--text-secondary);
    }

    .modal-content pre {
      white-space: pre-wrap;
      font-family: inherit;
      line-height: 1.6;
      color: var(--text-primary);
      background: var(--surface-subtle);
      padding: 1.25rem;
      border-radius: 12px;
      border: 1px solid var(--border);
      font-size: 0.9rem;
    }

    /* Loading Spinner */
    .spinner {
      border: 2px solid rgba(255, 255, 255, 0.3);
      border-top: 2px solid #ffffff;
      border-radius: 50%;
      width: 16px;
      height: 16px;
      animation: spin 0.8s linear infinite;
    }

    .spinner.blue {
      border-color: rgba(0, 113, 227, 0.2);
      border-top-color: var(--accent);
    }

    @keyframes spin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
    }

    .empty-state {
      text-align: center;
      padding: 3.5rem 1rem;
      color: var(--text-secondary);
    }

    .empty-state svg {
      width: 48px;
      height: 48px;
      margin-bottom: 1rem;
      opacity: 0.35;
    }

    /* User Profile Pill in Frosted Nav */
    .user-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      padding: 0.32rem 0.85rem 0.32rem 0.45rem;
      border-radius: 980px;
      font-size: 0.82rem;
      font-weight: 500;
      cursor: pointer;
      transition: all 0.15s ease;
      color: var(--text-primary);
    }

    .user-pill:hover {
      background: var(--surface-subtle-hover);
      border-color: var(--border-strong);
    }

    .user-avatar {
      width: 24px;
      height: 24px;
      border-radius: 50%;
      background: var(--accent);
      color: #fff;
      font-size: 0.75rem;
      font-weight: 700;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    /* Auth Modal Tabs & Segmented Controls */
    .auth-tabs {
      display: flex;
      background: var(--surface-subtle);
      border-radius: 12px;
      padding: 3px;
      margin-bottom: 1.25rem;
      border: 1px solid var(--border);
    }

    .auth-tab-btn {
      flex: 1;
      background: transparent;
      border: none;
      padding: 0.55rem 1rem;
      font-size: 0.88rem;
      font-weight: 500;
      border-radius: 9px;
      color: var(--text-secondary);
      cursor: pointer;
      transition: all 0.15s ease;
      font-family: inherit;
      text-align: center;
    }

    .auth-tab-btn.active {
      background: var(--pill-active-bg);
      color: var(--text-primary);
      font-weight: 600;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
    }

    .auth-banner-error {
      background: var(--danger-bg);
      border: 1px solid rgba(255, 59, 48, 0.25);
      color: var(--danger-text);
      padding: 0.65rem 0.85rem;
      border-radius: 10px;
      font-size: 0.82rem;
      margin-bottom: 1rem;
      display: none;
    }

    .auth-banner-success {
      background: var(--success-bg);
      border: 1px solid rgba(52, 199, 89, 0.25);
      color: var(--success-text);
      padding: 0.65rem 0.85rem;
      border-radius: 10px;
      font-size: 0.82rem;
      margin-bottom: 1rem;
      display: none;
    }

    .quick-demo-btn {
      width: 100%;
      background: var(--surface-subtle);
      border: 1px dashed var(--border);
      border-radius: 10px;
      padding: 0.6rem;
      font-size: 0.82rem;
      color: var(--accent);
      cursor: pointer;
      margin-top: 0.85rem;
      font-weight: 500;
      transition: all 0.15s ease;
      text-align: center;
    }

    .quick-demo-btn:hover {
      background: var(--accent-soft);
      border-color: var(--accent);
    }

    /* Email Dispatch Badges */
    .email-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      font-size: 0.75rem;
      font-weight: 500;
      padding: 0.25rem 0.65rem;
      border-radius: 20px;
    }

    .email-badge.sent {
      background: var(--success-bg);
      color: var(--success-text);
      border: 1px solid rgba(52, 199, 89, 0.25);
    }

    .email-badge.archived {
      background: var(--warning-bg);
      color: var(--warning-text);
      border: 1px solid rgba(255, 159, 10, 0.25);
    }

    .email-badge.failed {
      background: var(--danger-bg);
      color: var(--danger-text);
      border: 1px solid rgba(255, 59, 48, 0.25);
    }
  </style>
</head>
<body>
  <script>
    (function() {
      try {
        var saved = localStorage.getItem('jobpilot_theme');
        if (saved === 'dark') {
          document.documentElement.setAttribute('data-theme', 'dark');
        }
      } catch (e) {}
    })();
  </script>

  <!-- Apple Navigation -->
  <nav>
    <a href="/" class="brand">
      <div class="brand-icon">J</div>
      <span>JobPilot AI</span>
      <span class="tag-pill">Autonomous Career Agent</span>
    </a>

    <!-- Segmented Navigation Tabs -->
    <div class="nav-tabs">
      <button id="tabNavSearch" class="tab-btn active" onclick="switchTab('search')">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <circle cx="11" cy="11" r="8"></circle>
          <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
        </svg>
        Live Job Search
      </button>
      <button id="tabNavApps" class="tab-btn" onclick="switchTab('apps')">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
          <polyline points="14 2 14 8 20 8"></polyline>
          <line x1="16" y1="13" x2="8" y2="13"></line>
          <line x1="16" y1="17" x2="8" y2="17"></line>
          <polyline points="10 9 9 9 8 9"></polyline>
        </svg>
        Applications & Cover Letters
        <span id="navAppCount" class="tab-badge">0</span>
      </button>
    </div>

    <div class="nav-actions">
      <span id="applied-count-pill" class="tag-pill" style="display:none; color:var(--success-text); background:var(--success-bg)">0 Auto-Applied</span>
      <button id="themeToggleBtn" class="theme-toggle-btn" onclick="toggleTheme()" title="Toggle Light / Dark Appearance">
        <span id="themeToggleIcon">🌙</span>
        <span id="themeToggleLabel">Dark</span>
      </button>
      <a class="nav-link" onclick="openEmailConfigModal()" title="Configure SMTP Email Delivery">✉ Email Setup</a>
      <a class="nav-link" onclick="openRecordsModal()">Audit Ledger</a>

      <!-- User Auth State -->
      <div id="authNavLoggedOut" style="display:flex; gap:0.5rem; align-items:center;">
        <button class="btn-secondary" style="padding:0.4rem 0.85rem; font-size:0.82rem;" onclick="openAuthModal('signin')">Sign In</button>
        <button class="btn-primary" style="padding:0.4rem 0.95rem; font-size:0.82rem; width:auto;" onclick="openAuthModal('signup')">Sign Up</button>
      </div>

      <div id="authNavLoggedIn" style="display:none; align-items:center; gap:0.6rem;">
        <div class="user-pill" onclick="openAuthModal('profile')" title="Manage Career Profile">
          <div class="user-avatar" id="navUserAvatar">U</div>
          <span id="navUserName">User</span>
        </div>
        <button class="btn-secondary" style="padding:0.35rem 0.75rem; font-size:0.78rem" onclick="handleLogout()">Sign Out</button>
      </div>
    </div>
  </nav>

  <!-- Container -->
  <div class="container">

    <!-- ==================== TAB 1: LIVE SEARCH & APPLY ==================== -->
    <div id="pane-search" class="tab-pane active">
      <div class="hero">
        <h1>Find less. Match more.</h1>
        <p>Autonomous real-time live job discovery and intelligent application dispatch powered by Google Vertex AI.</p>
      </div>

      <div class="layout-grid">
        <!-- Search & Profile Card -->
        <div class="card">
          <div class="card-title">
            <span>Candidate Profile</span>
            <span class="tag-pill">Gemini 2.5 Flash</span>
          </div>

          <!-- Resume / CV Upload Dropzone -->
          <div id="dropZone" class="upload-zone" onclick="triggerFileInput()">
            <input type="file" id="resumeFileInput" accept=".pdf,.docx,.doc,.txt" style="display:none" onchange="handleFileSelect(event)">
            <div class="upload-icon">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="17 8 12 3 7 8"></polyline>
                <line x1="12" y1="3" x2="12" y2="15"></line>
              </svg>
            </div>
            <div class="upload-title">Upload Resume / CV</div>
            <div class="upload-sub">Drop PDF, DOCX, or TXT — AI auto-fills your profile</div>

            <div id="uploadStatus" class="upload-status"></div>
          </div>

          <form id="jobForm" onsubmit="handleSearch(event)">
            <div class="form-group">
              <label class="form-label">Full Name</label>
              <input type="text" id="applicant_name" class="form-input" placeholder="e.g. John Doe" required>
            </div>

            <div class="form-group">
              <label class="form-label">Applicant Email</label>
              <input type="email" id="applicant_email" class="form-input" placeholder="e.g. john.doe@example.com" required>
            </div>

            <div class="form-group">
              <label class="form-label">Target Role</label>
              <input type="text" id="job_title" class="form-input" placeholder="e.g. Software Engineer" required>
            </div>

            <div class="form-group">
              <label class="form-label">Preferred Location</label>
              <input type="text" id="preferred_location" class="form-input" placeholder="e.g. Baltimore, MD or Remote" required>
            </div>

            <div class="form-group">
              <label class="form-label">Minimum Salary ($ / yr)</label>
              <input type="number" id="minimum_salary" class="form-input" placeholder="e.g. 75000" step="1000">
            </div>

            <div class="form-group">
              <label class="form-label">Your Skills (Comma Separated)</label>
              <input type="text" id="user_skills" class="form-input" placeholder="e.g. Python, SQL, Git, Docker (comma separated)" oninput="renderSkillChips(this.value)">
              <div id="skillsPills" class="skills-chips"></div>
            </div>

            <div class="form-group">
              <label class="form-label">Background / Experience Summary</label>
              <textarea id="experience" class="form-textarea" placeholder="Brief summary of your background, experience, or education..."></textarea>
            </div>

            <div class="form-group" style="margin-top: 1.4rem;">
              <div class="slider-header">
                <label class="form-label" style="margin-bottom:0">Auto-Apply Threshold</label>
                <span id="threshVal" class="slider-val">80%</span>
              </div>
              <input type="range" id="auto_apply_threshold" min="50" max="100" value="80" oninput="updateThresh(this.value)">
              <p style="font-size:0.75rem; color:var(--text-secondary); margin-top:0.35rem">
                Jobs with a compatibility score of <span id="threshNotice">80%</span> or higher are automatically applied to.
              </p>
            </div>

            <button type="submit" id="submitBtn" class="btn-primary" style="margin-top:1.5rem">
              <span id="btnText">Search & Auto-Apply</span>
              <div id="btnSpinner" class="spinner" style="display:none"></div>
            </button>
          </form>
        </div>

        <!-- Results Stream -->
        <div>
          <div class="results-header">
            <div class="card-title" style="margin-bottom:0">Live Web Postings</div>
            <div id="resultsCount" class="results-count">Ready to search</div>
          </div>

          <div id="resultsFeed">
            <div class="card empty-state">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <circle cx="11" cy="11" r="8"></circle>
                <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
              </svg>
              <h3 style="font-size:1.1rem; font-weight:600; margin-bottom:0.35rem">No active search yet</h3>
              <p style="font-size:0.9rem">Upload your resume to auto-fill skills, then click "Search & Auto-Apply" to scan live jobs grounded with Google Search.</p>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- ==================== TAB 2: APPLICATIONS & PAIRED COVER LETTERS ==================== -->
    <div id="pane-apps" class="tab-pane">
      <div class="hero" style="margin-bottom: 1.5rem;">
        <h1>Submitted Applications</h1>
        <p>Review every autonomous application dispatched by JobPilot AI, paired side-by-side with its Gemini-generated cover letter and submission receipt.</p>
        <div id="appsScopeBanner" style="margin-top: 1rem; display:inline-flex; align-items:center; gap:0.5rem; font-size:0.82rem; padding:0.4rem 0.9rem; border-radius:980px; background:var(--surface-subtle); border:1px solid var(--border); color:var(--text-secondary);"></div>
      </div>

      <div class="app-ledger-layout">
        <!-- Applications List -->
        <div>
          <div class="card-title">
            <span>Dispatched Applications</span>
            <button class="btn-secondary" style="font-size:0.78rem; padding:0.3rem 0.6rem" onclick="loadApplications()">
              &#x21bb; Refresh
            </button>
          </div>
          <div id="appsListContainer" class="app-list-container">
            <div class="card empty-state" style="padding: 2rem 1rem;">
              <div class="spinner blue" style="margin: 0 auto 0.75rem auto;"></div>
              <p style="font-size: 0.85rem;">Loading submitted applications...</p>
            </div>
          </div>
        </div>

        <!-- Paired Cover Letter Preview Card -->
        <div>
          <div id="coverLetterView" class="document-card">
            <div class="empty-state" style="padding: 6rem 1rem;">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                <polyline points="14 2 14 8 20 8"></polyline>
              </svg>
              <h3 style="font-size: 1.15rem; font-weight: 600; margin-bottom: 0.4rem;">Select an Application</h3>
              <p style="font-size: 0.9rem;">Choose a submitted role from the list on the left to read its paired tailored cover letter and verify its submission details.</p>
            </div>
          </div>
        </div>
      </div>
    </div>

  </div>

  <!-- Detail Modal -->
  <div id="modalBackdrop" class="modal-backdrop" onclick="closeModal(event)">
    <div class="modal-sheet" onclick="event.stopPropagation()">
      <div class="modal-header">
        <h3 id="modalTitle" style="font-size:1.2rem; font-weight:600">Document View</h3>
        <button class="modal-close" onclick="closeModal()">&times;</button>
      </div>
      <div id="modalBody" class="modal-content">
        <pre id="modalPre"></pre>
      </div>
    </div>
  </div>

  <!-- User Authentication Modal (Sign In / Sign Up / Profile) -->
  <div id="authModalBackdrop" class="modal-backdrop" onclick="closeAuthModal(event)">
    <div class="modal-sheet" style="max-width: 460px;" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div>
          <h3 id="authModalHeading" style="font-size:1.25rem; font-weight:700; letter-spacing:-0.02em;">Account Access</h3>
          <p id="authModalSub" style="font-size:0.82rem; color:var(--text-secondary); margin-top:0.2rem">Sign in to save candidate preferences and receive real confirmation receipts.</p>
        </div>
        <button class="modal-close" onclick="closeAuthModal()">&times;</button>
      </div>

      <!-- Segmented Tab Controls -->
      <div class="auth-tabs" id="authTabsContainer">
        <button id="authTabSignIn" class="auth-tab-btn active" onclick="switchAuthTab('signin')">Sign In</button>
        <button id="authTabSignUp" class="auth-tab-btn" onclick="switchAuthTab('signup')">Create Account</button>
      </div>

      <div id="authAlertError" class="auth-banner-error"></div>
      <div id="authAlertSuccess" class="auth-banner-success"></div>

      <!-- Sign In Form -->
      <div id="authSignInPane">
        <form onsubmit="handleSignInSubmit(event)">
          <div class="form-group">
            <label class="form-label">Email Address</label>
            <input type="email" id="loginEmail" class="form-input" placeholder="you@example.com" required>
          </div>
          <div class="form-group">
            <label class="form-label">Password</label>
            <input type="password" id="loginPassword" class="form-input" placeholder="••••••••" required>
          </div>
          <button type="submit" id="loginSubmitBtn" class="btn-primary" style="margin-top:1.25rem;">
            <span id="loginSubmitText">Sign In to JobPilot AI</span>
            <div id="loginSpinner" class="spinner" style="display:none"></div>
          </button>
        </form>

        <button type="button" class="quick-demo-btn" onclick="quickFillDemoUser()">
          ⚡ Quick Demo Login
        </button>

        <p style="font-size:0.8rem; text-align:center; color:var(--text-secondary); margin-top:1.25rem">
          Don't have an account yet? <a href="#" style="color:var(--accent); text-decoration:none; font-weight:600" onclick="switchAuthTab('signup'); return false;">Create one now</a>
        </p>
      </div>

      <!-- Sign Up Form -->
      <div id="authSignUpPane" style="display:none">
        <form onsubmit="handleSignUpSubmit(event)">
          <div class="form-group">
            <label class="form-label">Full Name</label>
            <input type="text" id="signupName" class="form-input" placeholder="Full Name" required>
          </div>
          <div class="form-group">
            <label class="form-label">Email Address</label>
            <input type="email" id="signupEmail" class="form-input" placeholder="you@example.com" required>
          </div>
          <div class="form-group">
            <label class="form-label">Password (6+ chars)</label>
            <input type="password" id="signupPassword" class="form-input" placeholder="••••••••" minlength="6" required>
          </div>
          <div class="form-group">
            <label class="form-label">Target Role (Optional)</label>
            <input type="text" id="signupTitle" class="form-input" placeholder="e.g. Software Engineer">
          </div>
          <div class="form-group">
            <label class="form-label">Preferred Location (Optional)</label>
            <input type="text" id="signupLocation" class="form-input" placeholder="e.g. Baltimore, MD or Remote">
          </div>
          <button type="submit" id="signupSubmitBtn" class="btn-primary" style="margin-top:1.25rem;">
            <span id="signupSubmitText">Create Account</span>
            <div id="signupSpinner" class="spinner" style="display:none"></div>
          </button>
        </form>
        <p style="font-size:0.8rem; text-align:center; color:var(--text-secondary); margin-top:1.25rem">
          Already have an account? <a href="#" style="color:var(--accent); text-decoration:none; font-weight:600" onclick="switchAuthTab('signin'); return false;">Sign In</a>
        </p>
      </div>

      <!-- User Profile Pane (when authenticated) -->
      <div id="authProfilePane" style="display:none">
        <div style="background:var(--surface-subtle); border-radius:14px; padding:1.25rem; margin-bottom:1.25rem; border:1px solid var(--border);">
          <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.75rem;">
            <div class="user-avatar" id="profileAvatar" style="width:40px; height:40px; font-size:1.15rem;">U</div>
            <div>
              <div id="profileName" style="font-weight:600; font-size:1.05rem;">FirstName LastName</div>
              <div id="profileEmail" style="font-size:0.82rem; color:var(--text-secondary)">example@email.com</div>
            </div>
          </div>
          <div style="font-size:0.78rem; color:var(--text-tertiary);" id="profileJoined">Verified Member</div>
        </div>
        <button class="btn-primary" style="margin-bottom:0.75rem" onclick="applyUserToProfile(currentUser); closeAuthModal();">
          Populate Profile Into Job Search
        </button>
        <button class="btn-secondary" style="width:100%; justify-content:center; color:#ff3b30;" onclick="handleLogout(); closeAuthModal();">
          Sign Out
        </button>
      </div>

    </div>
  </div>

  <!-- Email Settings & Test Modal -->
  <div id="emailModalBackdrop" class="modal-backdrop" onclick="closeEmailModal(event)">
    <div class="modal-sheet" style="max-width: 540px;" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div>
          <h3 style="font-size:1.25rem; font-weight:700; letter-spacing:-0.02em;">Confirmation Email Dispatch</h3>
          <p style="font-size:0.82rem; color:var(--text-secondary); margin-top:0.2rem">Configure SMTP delivery for autonomous job submission receipts.</p>
        </div>
        <button class="modal-close" onclick="closeEmailModal()">&times;</button>
      </div>

      <div id="emailModalStatusBox" style="margin-bottom:1.25rem;"></div>

      <form onsubmit="handleSaveSmtp(event)">
        <div style="display:grid; grid-template-columns: 2fr 1fr; gap:0.75rem;">
          <div class="form-group">
            <label class="form-label">SMTP Host</label>
            <input type="text" id="smtpHost" class="form-input" placeholder="smtp.gmail.com">
          </div>
          <div class="form-group">
            <label class="form-label">Port</label>
            <input type="number" id="smtpPort" class="form-input" value="587">
          </div>
        </div>

        <div class="form-group">
          <label class="form-label">SMTP Username / Email</label>
          <input type="text" id="smtpUser" class="form-input" placeholder="your.email@gmail.com">
        </div>

        <div class="form-group">
          <label class="form-label">SMTP Password / App Password</label>
          <input type="password" id="smtpPassword" class="form-input" placeholder="App password or SMTP secret">
        </div>

        <div style="display:grid; grid-template-columns: 1fr 1fr; gap:0.75rem;">
          <div class="form-group">
            <label class="form-label">Sender Name</label>
            <input type="text" id="smtpFromName" class="form-input" value="JobPilot AI">
          </div>
          <div class="form-group">
            <label class="form-label">Security</label>
            <select id="smtpSecurity" class="form-input">
              <option value="tls" selected>STARTTLS (Port 587)</option>
              <option value="ssl">SSL (Port 465)</option>
            </select>
          </div>
        </div>

        <button type="submit" id="btnSaveSmtp" class="btn-primary" style="margin-top:0.5rem">
          Save Email Configuration
        </button>
      </form>

      <!-- Instant Test Email Dispatch Section -->
      <div style="margin-top: 1.75rem; border-top: 1px solid var(--border); padding-top: 1.25rem;">
        <h4 style="font-size:0.95rem; font-weight:600; margin-bottom:0.4rem;">Send Test Confirmation Receipt</h4>
        <p style="font-size:0.8rem; color:var(--text-secondary); margin-bottom:0.85rem">
          Dispatch a live sample receipt directly to your inbox to verify delivery.
        </p>
        <div style="display:flex; gap:0.6rem;">
          <input type="email" id="testEmailRecipient" class="form-input" placeholder="recipient@example.com">
          <button type="button" id="btnSendTestEmail" class="btn-secondary" style="white-space:nowrap; padding:0 1.2rem; font-weight:600;" onclick="handleSendTestEmail()">
            Send Test
          </button>
        </div>
        <div id="testEmailResult" style="margin-top:0.75rem; font-size:0.82rem; display:none;"></div>
      </div>

    </div>
  </div>

  <!-- Rendered Confirmation Email HTML Preview Modal -->
  <div id="emailPreviewModalBackdrop" class="modal-backdrop" onclick="closeEmailPreviewModal(event)">
    <div class="modal-sheet" style="max-width: 680px; padding: 1.5rem;" onclick="event.stopPropagation()">
      <div class="modal-header">
        <div>
          <h3 id="emailPreviewTitle" style="font-size:1.15rem; font-weight:600;">Confirmation Email Receipt</h3>
          <p id="emailPreviewRecipient" style="font-size:0.82rem; color:var(--text-secondary); margin-top:0.2rem;"></p>
        </div>
        <button class="modal-close" onclick="closeEmailPreviewModal()">&times;</button>
      </div>
      <div id="emailPreviewContainer" style="border: 1px solid var(--border); border-radius: 12px; overflow: hidden; background: #f5f5f7;">
        <iframe id="emailPreviewFrame" style="width: 100%; height: 520px; border: none; background: #fff;"></iframe>
      </div>
    </div>
  </div>

  <script>
    let currentResults = [];
    let submittedApplications = [];
    let selectedAppIndex = 0;
    let currentUser = null;
    let currentToken = localStorage.getItem('jobpilot_session_token') || null;

    // Guest submission ID tracking for seamless claiming on login/signup
    function getGuestSubmissionIds() {
      try {
        const raw = localStorage.getItem('jobpilot_guest_submissions');
        const arr = raw ? JSON.parse(raw) : [];
        return Array.isArray(arr) ? arr : [];
      } catch (e) {
        return [];
      }
    }

    function addGuestSubmissionId(subId) {
      if (!subId) return;
      const list = getGuestSubmissionIds();
      if (!list.includes(subId)) {
        list.push(subId);
        localStorage.setItem('jobpilot_guest_submissions', JSON.stringify(list));
      }
    }

    function clearGuestSubmissionIds() {
      localStorage.removeItem('jobpilot_guest_submissions');
    }

    // Theme Toggle (Optional Dark Mode)
    function syncThemeButton() {
      const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
      const iconEl = document.getElementById('themeToggleIcon');
      const labelEl = document.getElementById('themeToggleLabel');
      if (iconEl) iconEl.innerText = isDark ? '☀️' : '🌙';
      if (labelEl) labelEl.innerText = isDark ? 'Light' : 'Dark';
    }

    function toggleTheme() {
      const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
      const next = isDark ? 'light' : 'dark';
      if (next === 'dark') {
        document.documentElement.setAttribute('data-theme', 'dark');
      } else {
        document.documentElement.removeAttribute('data-theme');
      }
      try {
        localStorage.setItem('jobpilot_theme', next);
      } catch (e) {}
      syncThemeButton();
    }

    // Initial setup
    window.addEventListener('DOMContentLoaded', async () => {
      syncThemeButton();
      renderSkillChips(document.getElementById('user_skills').value);
      setupDragDrop();
      await checkAuth();
      loadEmailStatus();
      await loadApplications();
    });

    // ==================== AUTHENTICATION & SESSION LOGIC ====================
    async function checkAuth() {
      if (!currentToken) {
        renderLoggedOutNav();
        return;
      }

      try {
        const resp = await fetch('/api/auth/me?token=' + encodeURIComponent(currentToken));
        if (resp.ok) {
          const data = await resp.json();
          currentUser = data.user;
          renderLoggedInNav();
          applyUserToProfile(currentUser);
        } else {
          localStorage.removeItem('jobpilot_session_token');
          currentToken = null;
          currentUser = null;
          renderLoggedOutNav();
        }
      } catch (err) {
        console.warn('Authentication check notice:', err);
        renderLoggedOutNav();
      }
    }

    function renderLoggedInNav() {
      if (!currentUser) return;
      document.getElementById('authNavLoggedOut').style.display = 'none';
      const loggedInNav = document.getElementById('authNavLoggedIn');
      loggedInNav.style.display = 'flex';
      document.getElementById('navUserName').innerText = currentUser.name;
      const initial = (currentUser.name || 'U').trim().charAt(0).toUpperCase();
      document.getElementById('navUserAvatar').innerText = initial;
    }

    function renderLoggedOutNav() {
      document.getElementById('authNavLoggedOut').style.display = 'flex';
      document.getElementById('authNavLoggedIn').style.display = 'none';
    }

    function applyUserToProfile(user) {
      if (!user) return;
      if (user.name) document.getElementById('applicant_name').value = user.name;
      if (user.email) document.getElementById('applicant_email').value = user.email;
      if (user.preferred_title) document.getElementById('job_title').value = user.preferred_title;
      if (user.preferred_location) document.getElementById('preferred_location').value = user.preferred_location;
      if (user.minimum_salary) document.getElementById('minimum_salary').value = user.minimum_salary;
      if (user.skills) {
        document.getElementById('user_skills').value = user.skills;
        renderSkillChips(user.skills);
      }
      if (user.experience) document.getElementById('experience').value = user.experience;
    }

    function openAuthModal(tab) {
      clearAuthAlerts();
      const backdrop = document.getElementById('authModalBackdrop');
      backdrop.classList.add('open');

      if (tab === 'profile' && currentUser) {
        document.getElementById('authTabsContainer').style.display = 'none';
        document.getElementById('authSignInPane').style.display = 'none';
        document.getElementById('authSignUpPane').style.display = 'none';
        document.getElementById('authProfilePane').style.display = 'block';

        document.getElementById('profileName').innerText = currentUser.name;
        document.getElementById('profileEmail').innerText = currentUser.email;
        document.getElementById('profileAvatar').innerText = (currentUser.name || 'U').charAt(0).toUpperCase();
        document.getElementById('profileJoined').innerText = 'Registered candidate account';
        document.getElementById('authModalHeading').innerText = 'Candidate Account';
        document.getElementById('authModalSub').innerText = 'Your profile is active and synchronized.';
      } else {
        document.getElementById('authTabsContainer').style.display = 'flex';
        document.getElementById('authProfilePane').style.display = 'none';
        switchAuthTab(tab || 'signin');
      }
    }

    function closeAuthModal(e) {
      if (e && e.target && e.target !== document.getElementById('authModalBackdrop')) return;
      document.getElementById('authModalBackdrop').classList.remove('open');
      clearAuthAlerts();
    }

    function switchAuthTab(tab) {
      clearAuthAlerts();
      const tabSignIn = document.getElementById('authTabSignIn');
      const tabSignUp = document.getElementById('authTabSignUp');
      const paneSignIn = document.getElementById('authSignInPane');
      const paneSignUp = document.getElementById('authSignUpPane');

      if (tab === 'signup') {
        tabSignIn.classList.remove('active');
        tabSignUp.classList.add('active');
        paneSignIn.style.display = 'none';
        paneSignUp.style.display = 'block';
        document.getElementById('authModalHeading').innerText = 'Create Candidate Account';
        document.getElementById('authModalSub').innerText = 'Register to save your profile and receive dispatched applications.';
      } else {
        tabSignUp.classList.remove('active');
        tabSignIn.classList.add('active');
        paneSignUp.style.display = 'none';
        paneSignIn.style.display = 'block';
        document.getElementById('authModalHeading').innerText = 'Sign In to JobPilot AI';
        document.getElementById('authModalSub').innerText = 'Access your autonomous applications and cover letter ledger.';
      }
    }

    function showAuthError(msg) {
      const err = document.getElementById('authAlertError');
      err.innerText = msg;
      err.style.display = 'block';
      document.getElementById('authAlertSuccess').style.display = 'none';
    }

    function showAuthSuccess(msg) {
      const succ = document.getElementById('authAlertSuccess');
      succ.innerText = msg;
      succ.style.display = 'block';
      document.getElementById('authAlertError').style.display = 'none';
    }

    function clearAuthAlerts() {
      document.getElementById('authAlertError').style.display = 'none';
      document.getElementById('authAlertSuccess').style.display = 'none';
    }

    async function handleSignInSubmit(e) {
      e.preventDefault();
      clearAuthAlerts();
      const email = document.getElementById('loginEmail').value.trim();
      const password = document.getElementById('loginPassword').value;

      const btnText = document.getElementById('loginSubmitText');
      const spinner = document.getElementById('loginSpinner');
      const btn = document.getElementById('loginSubmitBtn');

      btn.disabled = true;
      btnText.innerText = 'Signing in...';
      spinner.style.display = 'block';

      try {
        const guestIds = getGuestSubmissionIds();
        const resp = await fetch('/api/auth/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ email, password, claim_submission_ids: guestIds })
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || 'Failed to sign in.');
        }

        currentToken = data.token;
        currentUser = data.user;
        localStorage.setItem('jobpilot_session_token', currentToken);
        clearGuestSubmissionIds();

        renderLoggedInNav();
        applyUserToProfile(currentUser);
        await loadApplications();
        showAuthSuccess('Welcome back, ' + currentUser.name + '!');
        setTimeout(() => closeAuthModal(), 900);
      } catch (err) {
        showAuthError(err.message);
      } finally {
        btn.disabled = false;
        btnText.innerText = 'Sign In to JobPilot AI';
        spinner.style.display = 'none';
      }
    }

    async function handleSignUpSubmit(e) {
      e.preventDefault();
      clearAuthAlerts();

      const name = document.getElementById('signupName').value.trim();
      const email = document.getElementById('signupEmail').value.trim();
      const password = document.getElementById('signupPassword').value;
      const title = document.getElementById('signupTitle').value.trim() || document.getElementById('job_title').value.trim();
      const loc = document.getElementById('signupLocation').value.trim() || document.getElementById('preferred_location').value.trim();
      const existingSkills = document.getElementById('user_skills').value.trim();
      const existingExp = document.getElementById('experience').value.trim();
      const existingSalary = parseInt(document.getElementById('minimum_salary').value) || 75000;

      const btnText = document.getElementById('signupSubmitText');
      const spinner = document.getElementById('signupSpinner');
      const btn = document.getElementById('signupSubmitBtn');

      btn.disabled = true;
      btnText.innerText = 'Creating account...';
      spinner.style.display = 'block';

      try {
        const guestIds = getGuestSubmissionIds();
        const resp = await fetch('/api/auth/signup', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name, email, password,
            preferred_title: title || 'Software Engineer',
            preferred_location: loc || 'Baltimore, MD',
            minimum_salary: existingSalary,
            skills: existingSkills || 'Python, SQL, Git, Docker',
            experience: existingExp || '',
            claim_submission_ids: guestIds
          })
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || 'Failed to register account.');
        }

        currentToken = data.token;
        currentUser = data.user;
        localStorage.setItem('jobpilot_session_token', currentToken);
        clearGuestSubmissionIds();

        renderLoggedInNav();
        applyUserToProfile(currentUser);
        await loadApplications();
        showAuthSuccess('Account created! Welcome, ' + currentUser.name + '.');
        setTimeout(() => closeAuthModal(), 900);
      } catch (err) {
        showAuthError(err.message);
      } finally {
        btn.disabled = false;
        btnText.innerText = 'Create Account';
        spinner.style.display = 'none';
      }
    }

    async function handleLogout() {
      if (currentToken) {
        try {
          await fetch('/api/auth/logout?token=' + encodeURIComponent(currentToken), { method: 'POST' });
        } catch (e) {
          console.warn('Logout notice:', e);
        }
      }
      localStorage.removeItem('jobpilot_session_token');
      currentToken = null;
      currentUser = null;
      renderLoggedOutNav();
      await loadApplications();
    }

    function quickFillDemoUser() {
      document.getElementById('loginEmail').value = 'demo@example.com';
      document.getElementById('loginPassword').value = 'secret123';
      // Trigger submission automatically
      document.getElementById('loginSubmitBtn').click();
    }

    // ==================== EMAIL SETTINGS & TEST DISPATCH ====================
    async function loadEmailStatus() {
      try {
        const resp = await fetch('/api/email/status');
        const data = await resp.json();
        const box = document.getElementById('emailModalStatusBox');
        if (!box) return;

        if (data.is_configured) {
          box.innerHTML = `
            <div style="background:var(--success-bg); border:1px solid rgba(52,199,89,0.3); color:var(--success-text); padding:0.75rem 1rem; border-radius:12px; font-size:0.85rem;">
              <strong>&#10003; Live SMTP Active:</strong> Ready to dispatch real emails via <strong>${escapeHtml(data.host)}:${data.port}</strong> (Sender: ${escapeHtml(data.sender)}).
            </div>
          `;
          document.getElementById('smtpHost').value = data.host || '';
          document.getElementById('smtpPort').value = data.port || 587;
          document.getElementById('smtpFromName').value = data.from_name || 'JobPilot AI';
        } else {
          box.innerHTML = `
            <div style="background:var(--warning-bg); border:1px solid rgba(255,159,10,0.3); color:var(--warning-text); padding:0.75rem 1rem; border-radius:12px; font-size:0.85rem;">
              <strong>&#9888; Local Archive Fallback Active:</strong> Confirmation emails are currently saved to disk in <code>jobpilot_applications/emails/</code>. Enter your SMTP credentials below to deliver live emails directly to candidates.
            </div>
          `;
        }
      } catch (err) {
        console.warn('Could not retrieve email configuration status:', err);
      }
    }

    function openEmailConfigModal() {
      loadEmailStatus();
      const userEmail = (currentUser && currentUser.email) || document.getElementById('applicant_email').value;
      if (userEmail) {
        document.getElementById('testEmailRecipient').value = userEmail;
      }
      document.getElementById('emailModalBackdrop').classList.add('open');
    }

    function closeEmailModal(e) {
      if (e && e.target && e.target !== document.getElementById('emailModalBackdrop')) return;
      document.getElementById('emailModalBackdrop').classList.remove('open');
    }

    async function handleSaveSmtp(e) {
      e.preventDefault();
      const host = document.getElementById('smtpHost').value.trim();
      const port = parseInt(document.getElementById('smtpPort').value) || 587;
      const user = document.getElementById('smtpUser').value.trim();
      const password = document.getElementById('smtpPassword').value;
      const fromName = document.getElementById('smtpFromName').value.trim();
      const security = document.getElementById('smtpSecurity').value;

      const btn = document.getElementById('btnSaveSmtp');
      btn.disabled = true;
      btn.innerText = 'Saving Configuration...';

      try {
        const resp = await fetch('/api/email/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            host, port, user, password,
            from_name: fromName || 'JobPilot AI',
            use_tls: security === 'tls',
            use_ssl: security === 'ssl'
          })
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || 'Could not save SMTP settings.');
        await loadEmailStatus();
        alert('SMTP configuration saved successfully!');
      } catch (err) {
        alert('Error saving SMTP settings: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.innerText = 'Save Email Configuration';
      }
    }

    async function handleSendTestEmail() {
      const recipient = document.getElementById('testEmailRecipient').value.trim();
      const resultBox = document.getElementById('testEmailResult');
      const btn = document.getElementById('btnSendTestEmail');

      if (!recipient || !recipient.includes('@')) {
        alert('Please enter a valid recipient email address.');
        return;
      }

      btn.disabled = true;
      btn.innerText = 'Sending...';
      resultBox.style.display = 'block';
      resultBox.className = 'upload-status parsing';
      resultBox.innerHTML = `<span>Dispatching confirmation receipt to ${escapeHtml(recipient)}...</span>`;

      try {
        const resp = await fetch('/api/email/test', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ recipient })
        });
        const data = await resp.json();

        if (data.status === 'sent') {
          resultBox.className = 'upload-status success';
          resultBox.innerHTML = `<strong>&#10003; Real Email Delivered:</strong> Successfully sent live confirmation email to ${escapeHtml(recipient)}! Check your inbox.`;
        } else if (data.status === 'archived_local') {
          resultBox.style.background = 'var(--warning-bg)';
          resultBox.style.color = 'var(--warning-text)';
          resultBox.style.border = '1px solid rgba(255,159,10,0.3)';
          resultBox.innerHTML = `<strong>&#9888; Archived to Disk:</strong> ${escapeHtml(data.message)}`;
        } else {
          resultBox.style.background = 'var(--danger-bg)';
          resultBox.style.color = 'var(--danger-text)';
          resultBox.style.border = '1px solid rgba(255,59,48,0.3)';
          resultBox.innerHTML = `<strong>Delivery Notice:</strong> ${escapeHtml(data.message || data.error)}`;
        }
      } catch (err) {
        resultBox.style.background = 'var(--danger-bg)';
        resultBox.style.color = 'var(--danger-text)';
        resultBox.innerHTML = `Error: ${escapeHtml(err.message)}`;
      } finally {
        btn.disabled = false;
        btn.innerText = 'Send Test';
      }
    }

    // ==================== EMAIL PREVIEW & RESEND LOGIC ====================
    function previewConfirmationEmail(idx) {
      const app = submittedApplications[idx];
      if (!app || !app.submission_id) return;

      document.getElementById('emailPreviewTitle').innerText = `Receipt: ${app.job_title} at ${app.company}`;
      document.getElementById('emailPreviewRecipient').innerText = `Target Recipient: ${app.applicant_email || 'Unspecified'} • Ref: ${app.submission_id}`;

      const frame = document.getElementById('emailPreviewFrame');
      frame.src = `/api/applications/${encodeURIComponent(app.submission_id)}/email-html?t=` + Date.now();
      document.getElementById('emailPreviewModalBackdrop').classList.add('open');
    }

    function previewCurrentResultEmail(idx) {
      const item = currentResults[idx];
      if (!item || !item.submission_id) return;

      document.getElementById('emailPreviewTitle').innerText = `Receipt: ${item.job.title} at ${item.job.company}`;
      document.getElementById('emailPreviewRecipient').innerText = `Target Recipient: ${document.getElementById('applicant_email').value} • Ref: ${item.submission_id}`;

      const frame = document.getElementById('emailPreviewFrame');
      frame.src = `/api/applications/${encodeURIComponent(item.submission_id)}/email-html?t=` + Date.now();
      document.getElementById('emailPreviewModalBackdrop').classList.add('open');
    }

    function closeEmailPreviewModal(e) {
      if (e && e.target && e.target !== document.getElementById('emailPreviewModalBackdrop')) return;
      document.getElementById('emailPreviewModalBackdrop').classList.remove('open');
    }

    async function resendConfirmationEmail(submissionId) {
      if (!submissionId) return;
      try {
        const resp = await fetch(`/api/applications/${encodeURIComponent(submissionId)}/resend-email`, {
          method: 'POST'
        });
        const data = await resp.json();
        if (resp.ok) {
          const dispatch = data.email_dispatch || {};
          alert(dispatch.message || 'Confirmation email re-dispatched successfully!');
          loadApplications();
        } else {
          alert('Failed to resend confirmation email: ' + (data.detail || 'Unknown error'));
        }
      } catch (err) {
        alert('Error resending email: ' + err.message);
      }
    }

    // Tab Navigation Switching
    async function switchTab(tabName) {
      document.getElementById('pane-search').classList.remove('active');
      document.getElementById('pane-apps').classList.remove('active');
      document.getElementById('tabNavSearch').classList.remove('active');
      document.getElementById('tabNavApps').classList.remove('active');

      if (tabName === 'search') {
        document.getElementById('pane-search').classList.add('active');
        document.getElementById('tabNavSearch').classList.add('active');
      } else {
        document.getElementById('pane-apps').classList.add('active');
        document.getElementById('tabNavApps').classList.add('active');
        await loadApplications();
      }
    }

    function updateThresh(val) {
      document.getElementById('threshVal').innerText = val + '%';
      document.getElementById('threshNotice').innerText = val + '%';
    }

    function renderSkillChips(text) {
      const pillsContainer = document.getElementById('skillsPills');
      if (!pillsContainer) return;
      const skills = (text || '').split(',').map(s => s.trim()).filter(Boolean);
      pillsContainer.innerHTML = skills.map(s => `<span class="skill-chip">${escapeHtml(s)}</span>`).join('');
    }

    // ==================== RESUME UPLOAD LOGIC ====================
    function triggerFileInput() {
      document.getElementById('resumeFileInput').click();
    }

    function setupDragDrop() {
      const dropZone = document.getElementById('dropZone');
      ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dropZone.classList.add('dragover');
        }, false);
      });

      ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          dropZone.classList.remove('dragover');
        }, false);
      });

      dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length) {
          uploadResumeFile(files[0]);
        }
      });
    }

    function handleFileSelect(e) {
      const files = e.target.files;
      if (files.length) {
        uploadResumeFile(files[0]);
      }
    }

    async function uploadResumeFile(file) {
      const statusBox = document.getElementById('uploadStatus');
      statusBox.className = 'upload-status parsing';
      statusBox.innerHTML = `
        <div class="spinner blue" style="width:14px; height:14px;"></div>
        <span>Analyzing "${escapeHtml(file.name)}" with Gemini 2.5 Flash...</span>
      `;

      const formData = new FormData();
      formData.append('file', file);

      try {
        const resp = await fetch('/api/upload-resume', {
          method: 'POST',
          body: formData
        });
        const resData = await resp.json();

        if (resp.ok && resData.profile) {
          const profile = resData.profile;

          // Auto-fill form fields
          if (profile.name) {
            document.getElementById('applicant_name').value = profile.name;
          }
          if (profile.email) {
            document.getElementById('applicant_email').value = profile.email;
          }
          if (profile.skills && profile.skills.length > 0) {
            document.getElementById('user_skills').value = profile.skills.join(', ');
            renderSkillChips(profile.skills.join(', '));
          }
          if (profile.summary) {
            document.getElementById('experience').value = profile.summary;
          }
          if (profile.location && !document.getElementById('preferred_location').value) {
            document.getElementById('preferred_location').value = profile.location;
          }

          statusBox.className = 'upload-status success';
          statusBox.innerHTML = `
            <strong>&#10003; Parsed Successfully:</strong> ${escapeHtml(file.name)}<br>
            <span style="font-size:0.75rem; color:var(--success-text)">
              ${profile.name ? profile.name + ' &bull; ' : ''}
              ${profile.email ? profile.email + ' &bull; ' : ''}
              ${(profile.skills || []).length} skills extracted
            </span>
          `;
        } else {
          throw new Error(resData.detail || 'Could not parse document structure.');
        }
      } catch (err) {
        statusBox.className = 'upload-status';
        statusBox.style.display = 'block';
        statusBox.style.background = 'var(--danger-bg)';
        statusBox.style.color = 'var(--danger-text)';
        statusBox.innerHTML = `Upload Error: ${escapeHtml(err.message)}`;
      }
    }

    // ==================== SEARCH & AUTO-APPLY LOGIC ====================
    async function handleSearch(e) {
      e.preventDefault();
      const btn = document.getElementById('submitBtn');
      const btnText = document.getElementById('btnText');
      const spinner = document.getElementById('btnSpinner');
      const feed = document.getElementById('resultsFeed');
      const countLabel = document.getElementById('resultsCount');

      btn.disabled = true;
      btnText.innerText = 'Searching live web...';
      spinner.style.display = 'block';
      feed.innerHTML = `
        <div class="card empty-state">
          <div class="spinner blue" style="margin: 0 auto 1rem auto; width:32px; height:32px;"></div>
          <h3 style="font-size:1.1rem; font-weight:600; margin-bottom:0.35rem">Scanning live web job listings...</h3>
          <p style="font-size:0.9rem">Grounding queries with Google Search and evaluating compatibility using Gemini 2.5 Flash.</p>
        </div>
      `;

      const payload = {
        applicant_name: document.getElementById('applicant_name').value.trim(),
        applicant_email: document.getElementById('applicant_email').value.trim(),
        job_title: document.getElementById('job_title').value.trim(),
        preferred_location: document.getElementById('preferred_location').value.trim(),
        minimum_salary: parseInt(document.getElementById('minimum_salary').value) || 0,
        user_skills: document.getElementById('user_skills').value.split(',').map(s => s.trim()).filter(Boolean),
        experience: document.getElementById('experience').value.trim(),
        auto_apply_threshold: parseInt(document.getElementById('auto_apply_threshold').value) || 80,
        token: currentToken
      };

      // Sync latest preferences to logged-in profile if authenticated
      if (currentToken && currentUser) {
        fetch('/api/auth/profile?token=' + encodeURIComponent(currentToken), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            name: payload.applicant_name,
            preferred_title: payload.job_title,
            preferred_location: payload.preferred_location,
            minimum_salary: payload.minimum_salary,
            skills: payload.user_skills.join(', '),
            experience: payload.experience
          })
        }).then(r => r.ok ? r.json() : null).then(res => {
          if (res && res.user) {
            currentUser = res.user;
            renderLoggedInNav();
          }
        }).catch(() => {});
      }

      try {
        const resp = await fetch('/api/search-and-apply', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        currentResults = data.jobs || [];

        if (!currentUser) {
          currentResults.forEach(item => {
            if (item.auto_applied && item.submission_id) {
              addGuestSubmissionId(item.submission_id);
            }
          });
        }

        renderResults(data);
        // Refresh applications ledger count
        await loadApplications();
      } catch (err) {
        feed.innerHTML = `
          <div class="card" style="border-left: 4px solid #ff3b30; color:#ff3b30">
            <strong>Search Error:</strong> ${err.message || 'Failed to complete real-time search.'}
          </div>
        `;
      } finally {
        btn.disabled = false;
        btnText.innerText = 'Search & Auto-Apply';
        spinner.style.display = 'none';
      }
    }

    function renderResults(data) {
      const feed = document.getElementById('resultsFeed');
      const countLabel = document.getElementById('resultsCount');
      const appliedPill = document.getElementById('applied-count-pill');

      const jobs = data.jobs || [];
      countLabel.innerText = `${jobs.length} position(s) found`;

      let autoAppliedCount = jobs.filter(j => j.auto_applied).length;
      if (autoAppliedCount > 0) {
        appliedPill.style.display = 'inline-block';
        appliedPill.innerText = `${autoAppliedCount} Auto-Applied`;
      }

      if (jobs.length === 0) {
        feed.innerHTML = `
          <div class="card empty-state">
            <h3 style="font-size:1.1rem; font-weight:600">No active positions found</h3>
            <p style="font-size:0.9rem">Try broadening your target job title or location.</p>
          </div>
        `;
        return;
      }

      feed.innerHTML = jobs.map((item, idx) => {
        const job = item.job;
        const score = item.score;
        const isAuto = item.auto_applied;

        return `
          <div class="job-card ${isAuto ? 'auto-applied' : ''}">
            <div class="job-top">
              <div>
                <div class="job-title">${escapeHtml(job.title)}</div>
                <div class="job-company">${escapeHtml(job.company)} &bull; <span>${escapeHtml(job.location)}</span></div>
              </div>
              <div>
                <span class="score-badge ${isAuto ? 'badge-auto' : 'badge-review'}">
                  ${isAuto ? '🚀 Auto-Applied · ' : ''}${score}% Match
                </span>
              </div>
            </div>

            <div class="job-meta">
              <span class="meta-chip salary">$${job.salary ? Number(job.salary).toLocaleString() : 'N/A'}</span>
              <span class="meta-chip">${escapeHtml(job.source || 'Real-Time Web')}</span>
              ${job.link_verified ? `<span class="meta-chip" style="background:var(--success-bg); color:var(--success-text); border-color:rgba(52,199,89,0.25); font-weight:600">&#10003; Verified Live Link</span>` : ''}
              ${(job.skills || []).map(s => `<span class="meta-chip">${escapeHtml(s)}</span>`).join('')}
            </div>

            ${item.reasons && item.reasons.length ? `
              <div class="reasoning-box">
                <div class="reasoning-title">Gemini Semantic Fit Assessment</div>
                <ul class="reasoning-list">
                  ${item.reasons.map(r => `<li>${escapeHtml(r)}</li>`).join('')}
                </ul>
              </div>
            ` : ''}

            <div class="job-actions">
              ${isAuto ? `
                <button class="btn-secondary btn-receipt" onclick="viewReceipt(${idx})">
                  Official Receipt (${escapeHtml(item.submission_id)})
                </button>
                <button class="btn-secondary" onclick="viewCoverLetter(${idx})">
                  Tailored Cover Letter
                </button>
                <button class="btn-secondary" onclick="previewCurrentResultEmail(${idx})">
                  ✉ View Email
                </button>
                <button class="btn-secondary" onclick="goToApplicationLedger('${escapeHtml(item.submission_id)}')">
                  View in Applications &rarr;
                </button>
              ` : `
                <button class="btn-secondary" onclick="applyManually(${idx})">
                  Generate Application Package
                </button>
              `}
              ${job.url ? `
                <a href="${job.url}" target="_blank" rel="noopener noreferrer" class="btn-secondary" style="margin-left:auto">
                  Job Link &nearr;
                </a>
              ` : ''}
            </div>
          </div>
        `;
      }).join('');
    }

    function viewReceipt(idx) {
      const item = currentResults[idx];
      if (!item || !item.receipt) return;
      document.getElementById('modalTitle').innerText = `Submission Receipt · ${item.submission_id}`;
      document.getElementById('modalPre').innerText = JSON.stringify(item.receipt, null, 2);
      document.getElementById('modalBackdrop').classList.add('open');
    }

    function viewCoverLetter(idx) {
      const item = currentResults[idx];
      if (!item || !item.cover_letter) return;
      document.getElementById('modalTitle').innerText = `Tailored Cover Letter · ${item.job.company}`;
      document.getElementById('modalPre').innerText = item.cover_letter;
      document.getElementById('modalBackdrop').classList.add('open');
    }

    async function applyManually(idx) {
      const item = currentResults[idx];
      if (!item) return;
      const applicantName = document.getElementById('applicant_name').value.trim();
      const applicantEmail = document.getElementById('applicant_email').value.trim();
      const skills = document.getElementById('user_skills').value.split(',').map(s => s.trim()).filter(Boolean);
      const exp = document.getElementById('experience').value.trim();

      const btn = event.target;
      btn.innerText = 'Generating...';
      btn.disabled = true;

      try {
        const resp = await fetch('/api/apply-single', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            job: item.job,
            applicant_name: applicantName,
            applicant_email: applicantEmail,
            user_skills: skills,
            experience: exp,
            match_score: item.score,
            token: currentToken
          })
        });
        const resData = await resp.json();
        item.auto_applied = true;
        item.submission_id = resData.submission_id;
        item.receipt = resData.application_record;
        item.cover_letter = resData.cover_letter;
        if (!currentUser && resData.submission_id) {
          addGuestSubmissionId(resData.submission_id);
        }
        renderResults({ jobs: currentResults });
        await loadApplications();
      } catch (err) {
        alert('Failed to package application: ' + err.message);
        btn.innerText = 'Generate Application Package';
        btn.disabled = false;
      }
    }

    // ==================== APPLICATIONS & PAIRED COVER LETTER TAB ====================
    async function loadApplications() {
      try {
        let url = '/api/applications';
        if (currentToken) {
          url += '?token=' + encodeURIComponent(currentToken);
        } else if (currentUser && currentUser.email) {
          url += '?email=' + encodeURIComponent(currentUser.email);
        }
        const resp = await fetch(url);
        const data = await resp.json();
        submittedApplications = data.applications || [];

        // Update nav badge cleanly
        const badge = document.getElementById('navAppCount');
        if (badge) {
          badge.innerText = submittedApplications.length;
          if (submittedApplications.length > 0) {
            badge.classList.add('green');
          } else {
            badge.classList.remove('green');
          }
        }

        // Update cohesive scope banner in Applications tab
        const scopeBanner = document.getElementById('appsScopeBanner');
        if (scopeBanner) {
          if (currentUser) {
            scopeBanner.innerHTML = `<span style="color:var(--success-text); font-weight:600">&#10003; Signed in:</span> Showing applications &amp; cover letters saved to <strong>${escapeHtml(currentUser.name)}</strong> (${escapeHtml(currentUser.email)})`;
          } else {
            scopeBanner.innerHTML = `<span>Guest Session &bull; <a href="#" onclick="openAuthModal('signin'); return false;" style="color:var(--accent); font-weight:600; text-decoration:none;">Sign in</a> or <a href="#" onclick="openAuthModal('signup'); return false;" style="color:var(--accent); font-weight:600; text-decoration:none;">Create account</a> to save applications to your profile</span>`;
          }
        }

        renderApplicationsList();
        if (submittedApplications.length > 0) {
          const safeIdx = (selectedAppIndex >= 0 && selectedAppIndex < submittedApplications.length) ? selectedAppIndex : 0;
          selectApplication(safeIdx);
        } else {
          renderEmptyCoverLetter();
        }
      } catch (err) {
        console.error('Error loading applications:', err);
      }
    }

    function renderApplicationsList() {
      const container = document.getElementById('appsListContainer');
      if (!container) return;

      if (submittedApplications.length === 0) {
        container.innerHTML = `
          <div class="card empty-state" style="padding: 2.5rem 1rem;">
            <p style="font-weight: 500; margin-bottom: 0.5rem">No applications submitted yet.</p>
            <p style="font-size: 0.8rem; color: var(--text-tertiary)">Run a live job search to auto-apply for compatible matches.</p>
          </div>
        `;
        return;
      }

      container.innerHTML = submittedApplications.map((app, idx) => {
        const isSelected = idx === selectedAppIndex;
        const dateStr = app.created_at ? new Date(app.created_at).toLocaleString(undefined, {
          month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'
        }) : 'Recently';
        const emailStatus = (app.email_dispatch && app.email_dispatch.status) || 'archived_local';

        return `
          <div class="app-item-card ${isSelected ? 'selected' : ''}" onclick="selectApplication(${idx})">
            <div class="app-item-title">${escapeHtml(app.job_title || 'Position')}</div>
            <div class="app-item-company">${escapeHtml(app.company || 'Company')} &bull; ${escapeHtml(app.location || 'Remote')}</div>
            <div class="app-item-meta">
              <span>${dateStr}</span>
              <span class="score-badge badge-auto" style="font-size:0.7rem; padding: 0.15rem 0.5rem">
                ${app.match_score || 80}% Match
              </span>
            </div>
            ${app.applicant_email ? `
              <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.73rem; color:var(--text-secondary); margin-top:0.35rem">
                <span>&#9993; ${escapeHtml(app.applicant_email)}</span>
                ${emailStatus === 'sent' ? `
                  <span style="color:var(--success-text); font-weight:600">&#10003; Sent</span>
                ` : `
                  <span style="color:var(--warning-text)">Archived</span>
                `}
              </div>
            ` : ''}
          </div>
        `;
      }).join('');
    }

    function selectApplication(idx) {
      selectedAppIndex = idx;
      renderApplicationsList();
      const app = submittedApplications[idx];
      if (!app) return;

      const view = document.getElementById('coverLetterView');
      const dateFormatted = app.created_at ? new Date(app.created_at).toLocaleDateString(undefined, {
        year: 'numeric', month: 'long', day: 'numeric'
      }) : 'Current Date';

      const coverLetter = app.cover_letter_text || 'Cover letter text not available on disk.';
      const emailStatus = (app.email_dispatch && app.email_dispatch.status) || 'archived_local';
      let emailBadgeHtml = '';
      if (emailStatus === 'sent') {
        emailBadgeHtml = `
          <div class="doc-meta-badge" style="background:var(--success-bg); color:var(--success-text); border-color:rgba(52,199,89,0.3)">
            <strong>✉ Confirmation Email:</strong> Delivered to candidate inbox
          </div>
        `;
      } else if (emailStatus === 'archived_local') {
        emailBadgeHtml = `
          <div class="doc-meta-badge" style="background:var(--warning-bg); color:var(--warning-text); border-color:rgba(255,159,10,0.3)">
            <strong>✉ Confirmation Email:</strong> Archived to disk (Configure SMTP for live send)
          </div>
        `;
      } else {
        emailBadgeHtml = `
          <div class="doc-meta-badge" style="background:var(--danger-bg); color:var(--danger-text); border-color:rgba(255,59,48,0.3)">
            <strong>✉ Confirmation Email:</strong> Delivery issue
          </div>
        `;
      }

      view.innerHTML = `
        <div class="doc-header">
          <div>
            <div class="doc-company">${escapeHtml(app.company || 'Target Organization')}</div>
            <div class="doc-position">${escapeHtml(app.job_title || 'Software Engineering Role')} &bull; ${escapeHtml(app.location || 'Location')}</div>
            <div style="font-size:0.8rem; color:var(--text-secondary); margin-top:0.25rem">
              Submitted: ${dateFormatted} &bull; Confirmation ID: <strong style="color:var(--text-primary)">${escapeHtml(app.submission_id || 'N/A')}</strong>
            </div>
          </div>
          <div class="doc-toolbar">
            <button class="btn-secondary" onclick="copyCoverLetterText()">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
              <span id="copyBtnText">Copy</span>
            </button>
            <button class="btn-secondary" onclick="viewAppReceipt(${idx})">
              Receipt
            </button>
            <button class="btn-secondary" onclick="previewConfirmationEmail(${idx})">
              ✉ View Email
            </button>
            <button class="btn-secondary" onclick="resendConfirmationEmail('${escapeHtml(app.submission_id)}')">
              ✉ Resend Email
            </button>
            ${app.portal_url && app.portal_url.startsWith('http') ? `
              <a href="${app.portal_url}" target="_blank" rel="noopener noreferrer" class="btn-secondary">
                Portal Link &nearr;
              </a>
            ` : ''}
          </div>
        </div>

        <div id="activeCoverLetterBody" class="doc-body">${escapeHtml(coverLetter)}</div>

        <div style="margin-top: 2rem; border-top: 1px solid var(--border); padding-top: 1rem; display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center;">
          <div class="doc-meta-badge">
            <strong>Candidate:</strong> ${escapeHtml(app.applicant_name || 'FirstName LastName')}
          </div>
          ${app.applicant_email ? `
            <div class="doc-meta-badge">
              <strong>Contact Email:</strong> ${escapeHtml(app.applicant_email)}
            </div>
          ` : ''}
          <div class="doc-meta-badge">
            <strong>Dispatch Channel:</strong> ${escapeHtml(app.submission_channel || 'JobPilot Automated Cloud Gateway')}
          </div>
          <div class="doc-meta-badge" style="background:var(--success-bg); color:var(--success-text); border-color:rgba(52,199,89,0.3)">
            <strong>Status:</strong> ${escapeHtml(app.status || 'SUBMITTED')}
          </div>
          ${emailBadgeHtml}
        </div>
      `;
    }

    function renderEmptyCoverLetter() {
      const view = document.getElementById('coverLetterView');
      view.innerHTML = `
        <div class="empty-state" style="padding: 6rem 1rem;">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
            <polyline points="14 2 14 8 20 8"></polyline>
          </svg>
          <h3 style="font-size: 1.15rem; font-weight: 600; margin-bottom: 0.4rem;">No Applications Dispatched Yet</h3>
          <p style="font-size: 0.9rem; margin-bottom: 1.25rem">Run a live job search and allow JobPilot AI to autonomously prepare applications for you.</p>
          <button class="btn-primary" style="display:inline-flex; width:auto; padding:0.6rem 1.25rem" onclick="switchTab('search')">
            Start Live Search
          </button>
        </div>
      `;
    }

    function copyCoverLetterText() {
      const el = document.getElementById('activeCoverLetterBody');
      const btn = document.getElementById('copyBtnText');
      if (!el) return;
      navigator.clipboard.writeText(el.innerText).then(() => {
        if (btn) btn.innerText = 'Copied!';
        setTimeout(() => { if (btn) btn.innerText = 'Copy'; }, 2000);
      });
    }

    function viewAppReceipt(idx) {
      const app = submittedApplications[idx];
      if (!app) return;
      document.getElementById('modalTitle').innerText = `Submission Receipt · ${app.submission_id || ''}`;
      document.getElementById('modalPre').innerText = JSON.stringify(app, null, 2);
      document.getElementById('modalBackdrop').classList.add('open');
    }

    async function goToApplicationLedger(submissionId) {
      await switchTab('apps');
      const idx = submittedApplications.findIndex(a => a.submission_id === submissionId);
      if (idx !== -1) {
        selectApplication(idx);
      }
    }

    async function openRecordsModal() {
      try {
        const url = currentToken ? ('/api/records?token=' + encodeURIComponent(currentToken)) : '/api/records';
        const resp = await fetch(url);
        const records = await resp.json();
        document.getElementById('modalTitle').innerText = currentUser
          ? `Audit Ledger · ${currentUser.email}`
          : 'Application Audit Ledger (Guest Session)';
        document.getElementById('modalPre').innerText = JSON.stringify(records, null, 2);
        document.getElementById('modalBackdrop').classList.add('open');
      } catch (e) {
        alert('Could not load ledger: ' + e.message);
      }
    }

    function closeModal() {
      document.getElementById('modalBackdrop').classList.remove('open');
    }

    function escapeHtml(str) {
      if (!str) return '';
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
    }
  </script>
</body>
</html>
"""


def _extract_token(token_param: Optional[str] = None, authorization: Optional[str] = None) -> Optional[str]:
    """Extract session token from query/body parameter or Bearer Authorization header."""
    if token_param and token_param.strip():
        return token_param.strip()
    if authorization and authorization.strip().lower().startswith("bearer "):
        return authorization.strip()[7:].strip()
    return None


def _resolve_session_user(token_param: Optional[str] = None, authorization: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Resolve authenticated user dict from session token if valid, else None."""
    tok = _extract_token(token_param, authorization)
    if not tok:
        return None
    return auth.get_user_by_session(tok)


def _record_belongs_to_user(rec: Dict[str, Any], user: Dict[str, Any]) -> bool:
    """Determine whether an application record belongs to the authenticated user."""
    user_id = user.get("id")
    user_email = (user.get("email") or "").strip().lower()

    rec_uid = rec.get("user_id")
    rec_acct_email = (rec.get("account_email") or "").strip().lower()
    rec_app_email = (rec.get("applicant_email") or "").strip().lower()

    if rec_uid is not None and user_id is not None and rec_uid == user_id:
        return True
    if rec_acct_email and user_email and rec_acct_email == user_email:
        return True
    # Match unowned legacy/pre-auth records created with this user's email
    if rec_uid is None and not rec_acct_email and rec_app_email and rec_app_email == user_email:
        return True
    return False


def _claim_applications_for_user(user: Dict[str, Any], submission_ids: Optional[List[str]] = None) -> int:
    """Associate unowned guest/legacy applications (matching IDs or user email) with the signed-in user."""
    if supabase_store.is_supabase_configured():
        try:
            return supabase_store.claim_applications(user, submission_ids)
        except Exception as exc:
            print(f"[!] Supabase claim_applications notice: {exc}")

    records_path = get_output_folder() / "application_records.json"
    if not records_path.exists():
        return 0

    claim_set = {sid.strip() for sid in (submission_ids or []) if sid and sid.strip()}
    user_email = (user.get("email") or "").strip().lower()
    user_id = user.get("id")

    try:
        records = json.loads(records_path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            return 0
    except Exception:
        return 0

    claimed = 0
    for rec in records:
        if rec.get("user_id") is not None or rec.get("account_email"):
            continue
        sub_id = (rec.get("submission_id") or "").strip()
        rec_email = (rec.get("applicant_email") or "").strip().lower()
        if (sub_id and sub_id in claim_set) or (user_email and rec_email == user_email):
            rec["user_id"] = user_id
            rec["account_email"] = user_email
            claimed += 1

    if claimed > 0:
        records_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return claimed


def _resolve_cover_letter_text(cl_path_str: Optional[str]) -> str:
    """Locate and read cover letter text across relative or serverless output paths."""
    if not cl_path_str:
        return ""
    candidates = [
        Path(cl_path_str),
        Path(".") / cl_path_str,
        get_output_folder() / Path(cl_path_str).name,
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                return p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
    return ""


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the minimal Apple-aesthetic single-page interface."""
    return HTMLResponse(content=HTML_CONTENT)


@app.post("/api/upload-resume")
async def upload_resume(file: UploadFile = File(...)):
    """Upload resume (PDF, DOCX, TXT) and parse skills, summary, name, email using Gemini on Vertex AI."""
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        parsed = parse_resume_content(contents, filename=file.filename or "resume.txt")
        return {
            "status": "success",
            "filename": file.filename,
            "profile": parsed
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse resume: {str(e)}")


@app.post("/api/search-and-apply")
def search_and_apply(req: SearchApplyRequest, authorization: Optional[str] = Header(default=None)):
    """Real-time live web job search with URL verification, Gemini holistic scoring, and autonomous auto-apply."""
    user = _resolve_session_user(req.token, authorization)

    # 1. Search & verify live web postings
    jobs = search_agent.search_jobs(
        job_title=req.job_title,
        location=req.preferred_location,
        mode="live"
    )

    # 2. Score compatibility using Gemini on Vertex AI
    ranked = match_agent.rank_jobs(
        jobs=jobs,
        preferred_location=req.preferred_location,
        minimum_salary=req.minimum_salary,
        user_skills=req.user_skills,
    )

    # 3. Autonomous dispatch for high matches
    processed_results = []
    for item in ranked:
        job = item["job"]
        score = item["score"]
        reasons = item["reasons"]

        is_auto = score >= req.auto_apply_threshold
        submission_id = None
        receipt = None
        cover_letter = None

        if is_auto:
            app_res = app_agent.auto_apply(
                job=job,
                applicant_name=req.applicant_name,
                applicant_email=req.applicant_email,
                user_skills=req.user_skills,
                experience=req.experience,
                match_score=score,
                user_id=user["id"] if user else None,
                account_email=user["email"] if user else "",
            )
            submission_id = app_res.get("submission_id")
            receipt = app_res.get("application_record")
            cover_letter = app_res.get("cover_letter")

        processed_results.append({
            "job": job,
            "score": score,
            "reasons": reasons,
            "auto_applied": is_auto,
            "submission_id": submission_id,
            "receipt": receipt,
            "cover_letter": cover_letter,
        })

    return {
        "status": "success",
        "jobs": processed_results,
        "count": len(processed_results),
    }


@app.post("/api/apply-single")
def apply_single(req: ApplySingleRequest, authorization: Optional[str] = Header(default=None)):
    """Manually trigger application packaging for a specific role."""
    user = _resolve_session_user(req.token, authorization)
    res = app_agent.auto_apply(
        job=req.job,
        applicant_name=req.applicant_name,
        applicant_email=req.applicant_email,
        user_skills=req.user_skills,
        experience=req.experience,
        match_score=req.match_score,
        user_id=user["id"] if user else None,
        account_email=user["email"] if user else "",
    )
    return res


@app.get("/api/applications")
def get_applications(
    token: Optional[str] = None,
    email: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
):
    """Retrieve submitted applications paired with cover letters, scoped cohesively to the logged-in user or guest session."""
    user = _resolve_session_user(token, authorization)
    if supabase_store.is_supabase_configured():
        try:
            applications = supabase_store.list_applications(user=user, email=email)
            return {
                "status": "success",
                "applications": applications,
                "count": len(applications),
                "storage": "supabase",
                "viewer_scope": "authenticated" if user else "guest",
                "viewer_email": user["email"] if user else None,
            }
        except Exception as e:
            return {"status": "error", "message": str(e), "applications": [], "count": 0}

    records_path = get_output_folder() / "application_records.json"
    if not records_path.exists():
        return {
            "status": "success",
            "applications": [],
            "count": 0,
            "viewer_scope": "authenticated" if user else "guest",
            "viewer_email": user["email"] if user else None,
        }
    try:
        data = json.loads(records_path.read_text(encoding="utf-8"))
        applications = []
        for rec in reversed(data):
            if user is not None:
                if not _record_belongs_to_user(rec, user):
                    continue
            elif email and email.strip():
                rec_email = (rec.get("applicant_email") or "").strip().lower()
                if rec_email != email.strip().lower():
                    continue
            else:
                # Logged out: show unowned/guest applications only (do not leak private account records)
                if rec.get("user_id") is not None or rec.get("account_email"):
                    continue

            rec_copy = dict(rec)
            rec_copy["cover_letter_text"] = _resolve_cover_letter_text(rec.get("cover_letter_file"))
            applications.append(rec_copy)
        return {
            "status": "success",
            "applications": applications,
            "count": len(applications),
            "viewer_scope": "authenticated" if user else "guest",
            "viewer_email": user["email"] if user else None,
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "applications": [], "count": 0}


@app.post("/api/applications/{submission_id}/resend-email")
def resend_application_email(submission_id: str):
    """Trigger redelivery of confirmation email receipt for an existing submission."""
    rec = None
    cl_text = ""

    if supabase_store.is_supabase_configured():
        try:
            rec = supabase_store.get_application_by_submission_id(submission_id)
            if rec:
                cl_text = rec.get("cover_letter_text") or _resolve_cover_letter_text(rec.get("cover_letter_file"))
        except Exception as exc:
            print(f"[!] Supabase resend lookup notice: {exc}")

    if rec is None:
        records_path = get_output_folder() / "application_records.json"
        if not records_path.exists():
            raise HTTPException(status_code=404, detail="No application records found.")
        try:
            data = json.loads(records_path.read_text(encoding="utf-8"))
            matching = [r for r in data if r.get("submission_id") == submission_id]
            if not matching:
                raise HTTPException(status_code=404, detail=f"Application {submission_id} not found.")
            rec = matching[-1]
            cl_text = _resolve_cover_letter_text(rec.get("cover_letter_file"))
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    try:
        email_res = send_application_confirmation_email({
            **rec,
            "cover_letter": cl_text
        })
        return {"status": "success", "email_dispatch": email_res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/applications/{submission_id}/email-html")
def get_application_email_html(submission_id: str):
    """Retrieve rendered HTML body for confirmation email receipt preview."""
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", submission_id)
    html_path = get_output_folder() / "emails" / f"confirmation_{safe_id}.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    if supabase_store.is_supabase_configured():
        try:
            rec = supabase_store.get_application_by_submission_id(submission_id)
            if rec:
                cl_text = rec.get("cover_letter_text") or _resolve_cover_letter_text(rec.get("cover_letter_file"))
                _, html_body = email_service.build_confirmation_email_content({**rec, "cover_letter": cl_text})
                return HTMLResponse(content=html_body)
        except Exception:
            pass

    # Fall back to rebuilding dynamically from local application record
    records_path = get_output_folder() / "application_records.json"
    if records_path.exists():
        try:
            records = json.loads(records_path.read_text(encoding="utf-8"))
            for r in records:
                if r.get("submission_id") == submission_id:
                    cl_text = _resolve_cover_letter_text(r.get("cover_letter_file"))
                    _, html_body = email_service.build_confirmation_email_content({**r, "cover_letter": cl_text})
                    return HTMLResponse(content=html_body)
        except Exception:
            pass
    raise HTTPException(status_code=404, detail="Confirmation email preview not found.")


# ==================== AUTHENTICATION ENDPOINTS ====================

@app.post("/api/auth/signup")
def auth_sign_up(req: SignUpRequest):
    """Register a new user account with hashed password and initial career preferences."""
    try:
        user = auth.create_user(
            name=req.name,
            email=req.email,
            password=req.password,
            preferred_title=req.preferred_title or "Software Engineer",
            preferred_location=req.preferred_location or "Baltimore, MD",
            minimum_salary=req.minimum_salary or 75000,
            skills=req.skills or "Python, SQL, Git, Docker",
            experience=req.experience or ""
        )
        token = auth.create_session(user["id"])
        claimed = _claim_applications_for_user(user, req.claim_submission_ids)
        return {
            "status": "success",
            "token": token,
            "user": user,
            "claimed_count": claimed,
            "message": "Account created successfully."
        }
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(err)}")


@app.post("/api/auth/login")
def auth_login(req: LoginRequest):
    """Authenticate user credentials and issue session token."""
    user = auth.authenticate_user(req.email, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = auth.create_session(user["id"])
    claimed = _claim_applications_for_user(user, req.claim_submission_ids)
    return {
        "status": "success",
        "token": token,
        "user": user,
        "claimed_count": claimed,
        "message": "Authenticated successfully."
    }


@app.post("/api/auth/claim-applications")
def auth_claim_applications(
    req: ClaimApplicationsRequest,
    token: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
):
    """Claim guest-session applications into the currently authenticated user's account."""
    user = _resolve_session_user(token, authorization)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    claimed = _claim_applications_for_user(user, req.submission_ids)
    return {"status": "success", "claimed_count": claimed}


@app.get("/api/auth/me")
def auth_me(token: Optional[str] = None):
    """Retrieve currently authenticated user profile via session token."""
    if not token:
        raise HTTPException(status_code=401, detail="Session token required.")
    user = auth.get_user_by_session(token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid.")
    return {"status": "success", "user": user}


@app.post("/api/auth/logout")
def auth_logout(token: Optional[str] = None):
    """Invalidate user session token."""
    if token:
        auth.delete_session(token)
    return {"status": "success", "message": "Logged out successfully."}


@app.post("/api/auth/profile")
def auth_update_profile(req: ProfileUpdateRequest, token: Optional[str] = None):
    """Update profile preferences for logged-in user."""
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")
    user = auth.get_user_by_session(token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid.")
    auth.update_user_profile(user["id"], req.model_dump(exclude_unset=True))
    updated = auth.get_user_by_session(token)
    return {"status": "success", "user": updated}


# ==================== EMAIL CONFIGURATION & TEST ENDPOINTS ====================

@app.get("/api/email/status")
def get_email_status():
    """Retrieve non-sensitive SMTP dispatch status and configuration summary."""
    return email_service.get_public_smtp_status()


@app.post("/api/email/config")
def update_email_config(req: SMTPConfigRequest):
    """Update and persist SMTP delivery configuration."""
    try:
        res = email_service.save_smtp_settings(
            host=req.host,
            port=req.port,
            user=req.user,
            password=req.password,
            from_name=req.from_name,
            from_email=req.from_email,
            use_tls=req.use_tls,
            use_ssl=req.use_ssl
        )
        return {"status": "success", "config": res}
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/email/test")
def test_email_dispatch(req: TestEmailRequest):
    """Dispatch a test confirmation email to verify user's SMTP inbox delivery."""
    if not req.recipient or "@" not in req.recipient:
        raise HTTPException(status_code=400, detail="Valid recipient email required.")
    res = send_test_email(req.recipient)
    return res


@app.get("/api/records")
def get_records(
    token: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
):
    """Retrieve application audit records scoped cohesively to the active user or guest session."""
    user = _resolve_session_user(token, authorization)
    if supabase_store.is_supabase_configured():
        try:
            return supabase_store.list_applications(user=user)
        except Exception:
            return []

    records_path = get_output_folder() / "application_records.json"
    if not records_path.exists():
        return []
    try:
        data = json.loads(records_path.read_text(encoding="utf-8"))
        if user is not None:
            return [rec for rec in data if _record_belongs_to_user(rec, user)]
        return [rec for rec in data if rec.get("user_id") is None and not rec.get("account_email")]
    except Exception:
        return []


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("Starting JobPilot AI Apple-Aesthetic Web Application...")
    print("Access the UI in your browser at: http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8000)
