"""
resume_parser.py

Extracts candidate details (Name, Email, Skills, Experience Summary)
from uploaded Resumes/CVs (PDF, DOCX, TXT) using Gemini 2.5 Flash on Vertex AI.
"""

import os
import io
import re
import json
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

import pypdf
import docx
from google.oauth2 import service_account
from google import genai
from google.genai import types


DEFAULT_PROJECT_ID = "sustained-node-511621-s7"
DEFAULT_VERTEX_LOCATION = "us-central1"
DEFAULT_CREDENTIALS_FILE = "service_account.json"


class ParsedResumeProfile(BaseModel):
    name: Optional[str] = Field(default="", description="Full name of candidate found in resume")
    email: Optional[str] = Field(default="", description="Candidate email address")
    skills: List[str] = Field(default_factory=list, description="Extracted technical and professional skills")
    summary: str = Field(default="", description="Professional 2-3 sentence career background summary")
    location: Optional[str] = Field(default="", description="Location or city/state if mentioned")
    suggested_role: Optional[str] = Field(default="", description="Suggested primary job title based on background")


def get_credentials(credentials_file: Optional[str] = None):
    creds_path = credentials_file or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", DEFAULT_CREDENTIALS_FILE)
    if os.path.exists(creds_path):
        return service_account.Credentials.from_service_account_file(
            creds_path,
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    import google.auth
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return creds


def extract_raw_text(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from PDF, DOCX, or plain text file bytes."""
    lower_name = filename.lower()
    text = ""

    if lower_name.endswith(".pdf"):
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            print(f"[!] PDF extraction warning: {e}")

    elif lower_name.endswith(".docx"):
        try:
            doc = docx.Document(io.BytesIO(file_bytes))
            for p in doc.paragraphs:
                if p.text:
                    text += p.text + "\n"
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text:
                            text += cell.text + " "
                    text += "\n"
        except Exception as e:
            print(f"[!] DOCX extraction warning: {e}")

    else:
        # Assume plain text / markdown
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="replace")

    return text.strip()


def parse_resume_content(
    file_bytes: bytes,
    filename: str,
    project_id: Optional[str] = None,
    location: Optional[str] = None,
    credentials_file: Optional[str] = None
) -> Dict[str, Any]:
    """Parse resume bytes into structured profile fields using Gemini 2.5 Flash."""
    raw_text = extract_raw_text(file_bytes, filename)
    if not raw_text:
        return {
            "name": "",
            "email": "",
            "skills": [],
            "summary": "Could not extract text from the uploaded document.",
            "location": "",
            "suggested_role": "",
        }

    proj = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT_ID)
    loc = location or os.getenv("VERTEX_AI_LOCATION", DEFAULT_VERTEX_LOCATION)
    creds = get_credentials(credentials_file)

    prompt = f"""You are an expert AI Resume Analyst for JobPilot AI.
Extract candidate information from the following resume text.

RESUME CONTENT:
\"\"\"
{raw_text[:12000]}
\"\"\"

INSTRUCTIONS:
1. Identify the candidate's Full Name and Email Address.
2. Extract all core technical skills, programming languages, cloud tools, frameworks, and domain proficiencies into a clean list.
3. Write a concise, compelling 2-3 sentence professional summary highlighting their key qualifications and experience.
4. Extract their general location (e.g. City, State) if available.
5. Suggest their target or primary job title (e.g. "Software Engineer").

Return strictly valid JSON conforming to the schema.
"""

    try:
        client = genai.Client(
            vertexai=True,
            project=proj,
            location=loc,
            credentials=creds
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ParsedResumeProfile,
                temperature=0.1
            )
        )

        if response.text:
            data = json.loads(response.text.strip())
            return {
                "name": data.get("name", "").strip(),
                "email": data.get("email", "").strip(),
                "skills": data.get("skills", []),
                "summary": data.get("summary", "").strip(),
                "location": data.get("location", "").strip(),
                "suggested_role": data.get("suggested_role", "").strip(),
            }
    except Exception as err:
        print(f"[!] Gemini resume parsing notice: {err}. Using rule-based fallback...")

    # Heuristic fallback if Gemini API is unreachable
    email_match = re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", raw_text)
    email = email_match.group(0) if email_match else ""

    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    name = lines[0] if lines else ""

    common_skills = [
        "Python", "JavaScript", "TypeScript", "Java", "C++", "C#", "SQL", "HTML", "CSS",
        "React", "Node.js", "Docker", "Kubernetes", "AWS", "Google Cloud", "Git", "Linux",
        "Machine Learning", "REST APIs", "Agile", "FastAPI", "Flask", "PostgreSQL"
    ]
    detected_skills = [s for s in common_skills if s.lower() in raw_text.lower()]

    summary = (
        f"Experienced professional skilled in {', '.join(detected_skills[:5])}."
        if detected_skills else "Experienced candidate."
    )

    return {
        "name": name,
        "email": email,
        "skills": detected_skills or ["Python", "Git"],
        "summary": summary,
        "location": "",
        "suggested_role": "Software Engineer",
    }
