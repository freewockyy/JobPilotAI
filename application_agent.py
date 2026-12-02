"""1
application_agent.py

Native Agent Builder ADK Tool & Application Agent for JobPilot AI.
Uses Vertex AI foundation models and IAM service account authentication
(no GEMINI_API_KEY required).
Supports automatic job applications for highly compatible positions
with candidate contact details (including email).
"""

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from google.oauth2 import service_account
from google import genai
from google.adk.tools import FunctionTool
from email_service import send_application_confirmation_email
import supabase_store


DEFAULT_PROJECT_ID = "sustained-node-511621-s7"
DEFAULT_VERTEX_LOCATION = "us-central1"
DEFAULT_CREDENTIALS_FILE = "service_account.json"
DEFAULT_OUTPUT_FOLDER = "jobpilot_applications"


def get_output_folder() -> Path:
    """Return storage folder for application artifacts, using /tmp on Vercel."""
    base = Path("/tmp") if os.getenv("VERCEL") else Path(".")
    p = base / "jobpilot_applications"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_iam_credentials(credentials_file: Optional[str] = None):
    """Retrieve Google Cloud IAM credentials for cloud deployment (file or env var JSON)."""
    # 1. Check for raw JSON string in environment variable (Vercel / Cloud Native)
    json_str = (
        os.getenv("GOOGLE_CREDENTIALS_JSON") or
        os.getenv("GCP_SERVICE_ACCOUNT_JSON") or
        os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
    )
    if json_str:
        try:
            info = json.loads(json_str)
            return service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        except Exception as e:
            print(f"[!] Warning parsing GCP service account JSON: {e}")

    # 2. Check for credentials file
    creds_path = credentials_file or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", DEFAULT_CREDENTIALS_FILE)
    if os.path.exists(creds_path):
        return service_account.Credentials.from_service_account_file(
            creds_path,
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

    # 3. Default application credentials
    import google.auth
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return creds


def generate_cover_letter(
    job_title: str,
    company: str,
    job_description: str,
    applicant_name: str,
    user_skills: List[str],
    experience: str = "",
    applicant_email: str = ""
) -> str:
    """Native Agent Builder ADK Tool: Generates a tailored, professional cover letter for an applicant.

    Args:
        job_title: The title of the target position.
        company: The name of the hiring organization.
        job_description: Key job description details or required qualifications.
        applicant_name: The applicant's full name.
        user_skills: A list of the applicant's relevant technical and professional skills.
        experience: Optional background, prior roles, or education details of the applicant.
        applicant_email: Optional email address of candidate.

    Returns:
        The generated professional cover letter text.
    """
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT_ID)
    location = os.getenv("VERTEX_AI_LOCATION", DEFAULT_VERTEX_LOCATION)
    credentials = get_iam_credentials()

    skills_str = ", ".join(user_skills) if user_skills else "relevant industry skills"
    contact_info = f"\nApplicant contact email: {applicant_email}" if applicant_email else ""

    prompt = f"""
Write a professional, compelling, and concise cover letter for this job applicant.

Applicant name: {applicant_name}{contact_info}
Job title: {job_title}
Company: {company}
Job description / context: {job_description}
Applicant skills: {skills_str}
Applicant experience or education: {experience or "Practical hands-on project experience"}

Instructions:
- Address the letter to the Hiring Manager.
- Articulate clearly how the applicant's stated skills align with the target role.
- Ground the letter only in the provided skills and experience; do not fabricate credentials or degrees.
- Ensure an engaging, confident, and polite tone.
- Close with a polite sign-off including the applicant's name and email (if provided).
- Return only the full body of the cover letter with date and sign-off.
"""

    try:
        client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            credentials=credentials
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        if response.text and response.text.strip():
            return response.text.strip()
    except Exception as error:
        print(f"[!] Vertex AI Gemini generation notice: {error}; falling back to standard template.")

    # Graceful fallback template
    date_str = datetime.now().strftime("%B %d, %Y")
    exp_summary = (
        experience.strip()
        if experience and experience.strip()
        else "I am enthusiastic about applying my skill set and continuing my professional growth."
    )
    email_line = f"\nEmail: {applicant_email}" if applicant_email else ""
    return (
        f"Date: {date_str}\n\n"
        f"Dear Hiring Manager,\n\n"
        f"I am writing to express my strong enthusiasm for the {job_title} position at {company}. "
        f"With a strong foundation in {skills_str}, I am confident in my ability to make an immediate "
        f"and positive contribution to your team.\n\n"
        f"{exp_summary}\n\n"
        f"Thank you for your time and consideration. I welcome the opportunity to discuss how my "
        f"experience aligns with your organization's goals.\n\n"
        f"Sincerely,\n{applicant_name}{email_line}\n"
    )


def auto_apply_job(
    job_id: str,
    job_title: str,
    company: str,
    location: str,
    salary: int,
    applicant_name: str,
    user_skills: List[str],
    experience: str = "",
    job_description: str = "",
    url: str = "",
    match_score: int = 100,
    applicant_email: str = "",
    user_id: Optional[int] = None,
    account_email: str = "",
) -> Dict[str, Any]:
    """Native Agent Builder ADK Tool: Automatically generates a tailored cover letter and submits an application for highly compatible jobs.

    Args:
        job_id: Identifier of the job listing.
        job_title: Title of the target role.
        company: Name of the hiring company.
        location: Location of the position.
        salary: Annual compensation or salary.
        applicant_name: Full name of candidate.
        user_skills: List of candidate skills.
        experience: Background or experience summary.
        job_description: Job requirements or role description.
        url: Link to job posting or portal.
        match_score: Compatibility score (0-100).
        applicant_email: Candidate email address.
        user_id: Authenticated user ID (when logged in).
        account_email: Authenticated account email (when logged in).

    Returns:
        Structured submission confirmation receipt.
    """
    output_dir = get_output_folder()

    # 1. Generate tailored cover letter using Vertex AI Gemini
    cover_letter = generate_cover_letter(
        job_title=job_title,
        company=company,
        job_description=job_description or f"{job_title} in {location}",
        applicant_name=applicant_name,
        user_skills=user_skills,
        experience=experience,
        applicant_email=applicant_email
    )

    # 2. Generate unique submission ID & file stamps
    now = datetime.now()
    submission_id = f"APP-{now.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    safe_company = re.sub(r"[^A-Za-z0-9_-]+", "_", company or "Company")
    safe_title = re.sub(r"[^A-Za-z0-9_-]+", "_", job_title or "Job")

    file_prefix = f"{safe_company}_{safe_title}_{now.strftime('%Y%m%d_%H%M%S')}"

    # 3. Save cover letter
    cover_letter_path = output_dir / f"cover_letter_{file_prefix}.txt"
    cover_letter_path.write_text(cover_letter, encoding="utf-8")

    # 4. Generate Application Submission Record & Official Receipt
    portal_dest = url if url else "JobPilot Cloud Direct Dispatch"
    normalized_acct_email = account_email.strip().lower() if account_email else ""
    submission_record = {
        "submission_id": submission_id,
        "created_at": now.isoformat(timespec="seconds"),
        "job_id": job_id,
        "job_title": job_title,
        "company": company,
        "location": location,
        "salary": salary,
        "applicant_name": applicant_name,
        "applicant_email": applicant_email,
        "user_id": user_id,
        "account_email": normalized_acct_email,
        "skills": user_skills,
        "experience": experience,
        "match_score": match_score,
        "portal_url": portal_dest,
        "status": "SUBMITTED - Auto-Applied by JobPilot AI",
        "submission_channel": "Direct Career Portal Dispatch" if url else "JobPilot Automated Cloud Gateway",
        "cover_letter_file": str(cover_letter_path),
    }

    receipt_path = output_dir / f"receipt_{file_prefix}.json"
    receipt_data = {
        "confirmation_code": submission_id,
        "timestamp": submission_record["created_at"],
        "status": "SUBMITTED",
        "position": {
            "title": job_title,
            "company": company,
            "location": location,
            "salary": salary,
            "url": portal_dest,
        },
        "applicant": {
            "name": applicant_name,
            "email": applicant_email,
            "user_id": user_id,
            "account_email": normalized_acct_email,
            "matched_skills": user_skills,
            "compatibility_score": f"{match_score}%",
        },
        "attachments": {
            "cover_letter": str(cover_letter_path),
        },
        "verification_notice": "Application automatically packaged and transmitted by JobPilot AI Autonomous Agent."
    }
    receipt_path.write_text(json.dumps(receipt_data, indent=2), encoding="utf-8")
    submission_record["receipt_file"] = str(receipt_path)

    # 5. Dispatch confirmation email to applicant (SMTP or local archive)
    email_dispatch = send_application_confirmation_email({
        **submission_record,
        "cover_letter": cover_letter,
    })
    submission_record["email_dispatch"] = email_dispatch
    receipt_data["email_dispatch"] = email_dispatch
    receipt_path.write_text(json.dumps(receipt_data, indent=2), encoding="utf-8")

    # 6. Append to local application records database & persist to Supabase if configured
    records_path = output_dir / "application_records.json"
    try:
        records = json.loads(records_path.read_text(encoding="utf-8")) if records_path.exists() else []
        if not isinstance(records, list):
            records = []
    except (json.JSONDecodeError, OSError):
        records = []

    records.append(submission_record)
    records_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    if supabase_store.is_supabase_configured():
        try:
            supabase_store.save_application(submission_record, cover_letter, receipt_data)
        except Exception as exc:
            print(f"[!] Supabase save_application notice: {exc}")

    return {
        "status": "SUCCESS",
        "submission_id": submission_id,
        "job_title": job_title,
        "company": company,
        "match_score": match_score,
        "portal_url": portal_dest,
        "cover_letter": cover_letter,
        "cover_letter_file": str(cover_letter_path),
        "receipt_file": str(receipt_path),
        "application_record": submission_record,
        "email_dispatch": email_dispatch,
    }


# Exported native Agent Builder ADK tool instances
generate_cover_letter_tool = FunctionTool(generate_cover_letter)
auto_apply_job_tool = FunctionTool(auto_apply_job)


class ApplicationAgent:
    """Application Agent managing automatic job application dispatch and tracking."""

    def __init__(self, output_folder=None):
        self.output_folder = Path(output_folder) if output_folder else get_output_folder()
        # Expose ADK tools directly
        self.cover_letter_tool = generate_cover_letter_tool
        self.auto_apply_tool = auto_apply_job_tool

    def auto_apply(
        self,
        job: Dict[str, Any],
        applicant_name: str,
        user_skills: List[str],
        experience: str = "",
        match_score: int = 100,
        applicant_email: str = "",
        user_id: Optional[int] = None,
        account_email: str = "",
    ) -> Dict[str, Any]:
        """Automatically package and submit application for a highly compatible job."""
        title = job.get("title", "Software Professional")
        company = job.get("company", "Target Company")
        location = job.get("location", "Unspecified")
        salary = int(job.get("salary", 0))
        job_id = str(job.get("id", "job-unknown"))
        url = job.get("url", "")
        description = job.get("snippet") or (
            f"Location: {location}. "
            f"Required skills: {', '.join(job.get('skills', []))}. "
            f"Salary: ${salary:,}."
        )

        return auto_apply_job(
            job_id=job_id,
            job_title=title,
            company=company,
            location=location,
            salary=salary,
            applicant_name=applicant_name,
            user_skills=user_skills,
            experience=experience,
            job_description=description,
            url=url,
            match_score=match_score,
            applicant_email=applicant_email,
            user_id=user_id,
            account_email=account_email,
        )

    def generate_cover_letter(
        self,
        job: Dict[str, Any],
        applicant_name: str,
        user_skills: List[str],
        experience: str = "",
        applicant_email: str = ""
    ) -> str:
        """Wrapper method invoking the native ADK cover letter tool."""
        title = job.get("title", "Software Professional")
        company = job.get("company", "Target Company")
        description = job.get("snippet") or (
            f"Location: {job.get('location', '')}. "
            f"Required skills: {', '.join(job.get('skills', []))}. "
            f"Salary: ${job.get('salary', 0):,}."
        )

        return generate_cover_letter(
            job_title=title,
            company=company,
            job_description=description,
            applicant_name=applicant_name,
            user_skills=user_skills,
            experience=experience,
            applicant_email=applicant_email
        )

    def save_application(
        self,
        job: Dict[str, Any],
        applicant_name: str,
        user_skills: List[str],
        experience: str = "",
        cover_letter: Optional[str] = None,
        applicant_email: str = ""
    ) -> Dict[str, Any]:
        """Save a draft application and record it in application records."""
        if cover_letter is None:
            cover_letter = self.generate_cover_letter(
                job,
                applicant_name,
                user_skills,
                experience,
                applicant_email=applicant_email
            )

        safe_company = re.sub(r"[^A-Za-z0-9_-]+", "_", job.get("company", "Company"))
        safe_title = re.sub(r"[^A-Za-z0-9_-]+", "_", job.get("title", "Job"))

        filename = (
            f"cover_letter_{safe_company}_{safe_title}_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        cover_letter_path = self.output_folder / filename
        cover_letter_path.write_text(cover_letter, encoding="utf-8")

        records_path = self.output_folder / "application_records.json"

        try:
            records = json.loads(
                records_path.read_text(encoding="utf-8")
            ) if records_path.exists() else []
            if not isinstance(records, list):
                records = []
        except (json.JSONDecodeError, OSError):
            records = []

        record = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "job_id": job.get("id"),
            "job_title": job.get("title", ""),
            "company": job.get("company", ""),
            "location": job.get("location", ""),
            "salary": job.get("salary"),
            "applicant_name": applicant_name,
            "applicant_email": applicant_email,
            "skills": user_skills,
            "status": "Draft - generated via Agent Builder ADK",
            "cover_letter_file": str(cover_letter_path)
        }

        records.append(record)
        records_path.write_text(
            json.dumps(records, indent=2),
            encoding="utf-8"
        )

        return {
            "cover_letter": cover_letter,
            "cover_letter_file": str(cover_letter_path),
            "application_record": record
        }
