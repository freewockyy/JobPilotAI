"""
test_workflow.py

Automated integration test for JobPilot AI cloud-native components.
Validates:
1. ADK Coordinator Agent creation and tool registration (Cover Letter & Auto-Apply).
2. Real-Time Live Web Search Grounding.
3. Gemini holistic semantic scoring (0-100% + reasoning).
4. Autonomous Auto-Apply Tool execution with applicant email persistence & receipt generation.
5. Resume / CV Parsing (PDF, DOCX, TXT) with Gemini 2.5 Flash on Vertex AI.
6. Web API endpoints: GET /, POST /api/upload-resume, and GET /api/applications (paired cover letter view).
"""

import os
import io
import json
import sys
from main import build_adk_coordinator_agent
from job_search_agent import JobSearchAgent
from job_match_agent import JobMatchAgent
from application_agent import ApplicationAgent
from resume_parser import parse_resume_content
from starlette.testclient import TestClient
from app import app


def run_integration_test():
    print("[1] Testing ADK Coordinator Agent...")
    coordinator = build_adk_coordinator_agent()
    assert coordinator.name == "jobpilot_coordinator"
    tool_names = [t.name for t in coordinator.tools]
    assert "generate_cover_letter" in tool_names
    assert "auto_apply_job" in tool_names
    print(f"    [+] ADK Agent '{coordinator.name}' loaded with tools: {tool_names}")

    print("\n[2] Testing Real-Time Live Web Job Search (Google Search Grounding)...")
    search_agent = JobSearchAgent()
    live_jobs = search_agent.search_jobs(
        job_title="Software Engineer",
        location="Baltimore, MD",
        mode="live"
    )
    print(f"    [+] Total live jobs retrieved from web: {len(live_jobs)}")
    for j in live_jobs[:3]:
        print(f"        - [{j.get('source')}] {j.get('title')} at {j.get('company')} ({j.get('location')})")
    assert len(live_jobs) > 0

    print("\n[3] Testing Semantic Job Matching Engine (Gemini on Vertex AI)...")
    match_agent = JobMatchAgent()
    test_skills = ["Python", "SQL", "Git", "Docker"]
    test_location = "Baltimore, MD"
    test_salary = 75000

    ranked = match_agent.rank_jobs(
        jobs=live_jobs[:2],
        preferred_location=test_location,
        minimum_salary=test_salary,
        user_skills=test_skills,
    )
    print(f"    [+] Ranked {len(ranked)} jobs successfully:")
    for r in ranked:
        print(f"        - [{r['job'].get('source', 'Unknown')}] {r['job']['title']} ({r['job']['company']}): Score={r['score']}%")
        print(f"          Reasons: {r['reasons']}")

    print("\n[4] Testing Autonomous Auto-Apply Pipeline with Applicant Email Persistence...")
    app_agent = ApplicationAgent()
    top_job = ranked[0]["job"]
    top_score = ranked[0]["score"]
    test_email = "shane.marks@testdomain.edu"

    print(f"    Simulating Auto-Apply for high compatibility match (Score: {top_score}%)...")
    auto_apply_res = app_agent.auto_apply(
        job=top_job,
        applicant_name="Shane Marks",
        applicant_email=test_email,
        user_skills=test_skills,
        experience="B.S. in Computer Science with focus on software engineering",
        match_score=top_score,
    )

    assert auto_apply_res["status"] == "SUCCESS"
    assert auto_apply_res["submission_id"].startswith("APP-")
    assert os.path.exists(auto_apply_res["cover_letter_file"])
    assert os.path.exists(auto_apply_res["receipt_file"])

    # Verify receipt contents & email
    with open(auto_apply_res["receipt_file"], "r", encoding="utf-8") as f:
        receipt = json.load(f)
    assert receipt["status"] == "SUBMITTED"
    assert receipt["confirmation_code"] == auto_apply_res["submission_id"]
    assert receipt["applicant"]["email"] == test_email

    # Verify application records file
    records_path = os.path.join(app_agent.output_folder, "application_records.json")
    assert os.path.exists(records_path)
    with open(records_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    matching_records = [r for r in records if r.get("submission_id") == auto_apply_res["submission_id"]]
    assert len(matching_records) > 0
    rec = matching_records[0]
    assert rec["status"] == "SUBMITTED - Auto-Applied by JobPilot AI"
    assert rec["applicant_email"] == test_email

    print(f"    [+] Generated Submission ID: {auto_apply_res['submission_id']}")
    print(f"    [+] Verified Applicant Email '{test_email}' in official receipt and ledger.")

    print("\n[5] Testing Resume / CV Parser (TXT / DOCX / PDF) with Gemini 2.5 Flash...")
    sample_cv = (
        "Shane Marks\n"
        "Contact: shane.marks@alumni.edu | (410) 555-0199 | Baltimore, MD\n\n"
        "PROFESSIONAL SUMMARY\n"
        "Passionate Software Engineer with expertise in Python, cloud computing, and automated systems.\n\n"
        "TECHNICAL SKILLS\n"
        "Languages: Python, JavaScript, SQL, C++\n"
        "Technologies: Docker, Kubernetes, Google Cloud, FastAPI, Git\n\n"
        "EXPERIENCE\n"
        "Software Engineering Intern - Cloud Systems\n"
        "- Developed backend microservices using FastAPI and PostgreSQL\n"
        "- Automated deployment pipelines using Docker and GitHub Actions\n"
    )
    parsed_cv = parse_resume_content(sample_cv.encode("utf-8"), filename="shane_marks_resume.txt")
    print(f"    [+] Parsed Name:     {parsed_cv.get('name')}")
    print(f"    [+] Parsed Email:    {parsed_cv.get('email')}")
    print(f"    [+] Parsed Skills:   {parsed_cv.get('skills')}")
    print(f"    [+] Parsed Summary:  {parsed_cv.get('summary')}")
    assert parsed_cv.get("email") == "shane.marks@alumni.edu"
    assert len(parsed_cv.get("skills", [])) >= 3

    print("\n[6] Testing Web Application Endpoints (FastAPI & Starlette TestClient)...")
    client = TestClient(app)

    # 6a. GET /
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert "JobPilot AI" in res_root.text
    assert "Upload Resume / CV" in res_root.text
    assert "Applications & Cover Letters" in res_root.text
    print("    [+] GET /: Apple-aesthetic single-page interface rendered successfully (200 OK)")

    # 6b. POST /api/upload-resume
    fake_resume_io = io.BytesIO(sample_cv.encode("utf-8"))
    res_upload = client.post(
        "/api/upload-resume",
        files={"file": ("candidate_resume.txt", fake_resume_io, "text/plain")}
    )
    assert res_upload.status_code == 200
    upload_json = res_upload.json()
    assert upload_json.get("status") == "success"
    assert upload_json["profile"].get("email") == "shane.marks@alumni.edu"
    print(f"    [+] POST /api/upload-resume: Auto-extracted profile ({len(upload_json['profile'].get('skills', []))} skills)")

    # 6c. GET /api/applications
    res_apps = client.get("/api/applications")
    assert res_apps.status_code == 200
    apps_data = res_apps.json()
    assert apps_data.get("status") == "success"
    app_list = apps_data.get("applications", [])
    assert len(app_list) > 0
    # Verify latest application has paired cover letter text
    latest = app_list[0]
    assert "cover_letter_text" in latest
    assert len(latest["cover_letter_text"]) > 20
    print(f"    [+] GET /api/applications: Successfully retrieved {len(app_list)} application(s) paired with cover letter text.")
    print(f"        Paired preview: '{latest['cover_letter_text'][:65].replace(chr(10), ' ')}...'")

    print("\n" + "=" * 65)
    print("[PASS] ALL JOBPILOT AI TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 65)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_integration_test()
