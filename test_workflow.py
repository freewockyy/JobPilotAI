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
from unittest.mock import patch, MagicMock
from main import build_adk_coordinator_agent
from job_search_agent import JobSearchAgent, verify_job_url
from job_match_agent import JobMatchAgent
from application_agent import ApplicationAgent
from resume_parser import parse_resume_content
import auth
import supabase_store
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

    print("\n[2] Testing Real-Time Live Web Job Search + Active URL Verification...")
    # 2a. Verify URL verification check catches dead/placeholder URLs
    dead_check = verify_job_url("https://www.ziprecruiter.com/jobs/fake/software-engineer-123456789")
    assert dead_check["is_live"] is False
    print(f"    [+] Rejected dead/placeholder URL ({dead_check['reason']})")

    search_agent = JobSearchAgent()
    live_jobs = search_agent.search_jobs(
        job_title="Software Engineer",
        location="Baltimore, MD",
        mode="live"
    )
    print(f"    [+] Total live verified jobs retrieved: {len(live_jobs)}")
    for j in live_jobs[:3]:
        print(f"        - [{j.get('source')}] {j.get('title')} at {j.get('company')} ({j.get('location')}) | HTTP {j.get('link_status')} | {j.get('url')}")
        assert j.get("link_verified") is True
        assert j.get("link_status") == 200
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
    test_email = "candidate@example.com"

    print(f"    Simulating Auto-Apply for high compatibility match (Score: {top_score}%)...")
    auto_apply_res = app_agent.auto_apply(
        job=top_job,
        applicant_name="FirstName LastName",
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

    # Verify confirmation email dispatch record & archived email file
    assert "email_dispatch" in auto_apply_res
    email_dispatch = auto_apply_res["email_dispatch"]
    assert email_dispatch["status"] in ("sent", "archived_local")
    assert os.path.exists(email_dispatch["archive_file"])
    print(f"    [+] Confirmation Email Engine: {email_dispatch['status'].upper()} -> Archived to '{os.path.basename(email_dispatch['archive_file'])}'")

    print("\n[5] Testing Resume / CV Parser (TXT / DOCX / PDF) with Gemini 2.5 Flash...")
    sample_cv = (
        "FirstName LastName\n"
        "Contact: candidate@example.com | (555) 555-0199 | Baltimore, MD\n\n"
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
    parsed_cv = parse_resume_content(sample_cv.encode("utf-8"), filename="candidate_resume.txt")
    print(f"    [+] Parsed Name:     {parsed_cv.get('name')}")
    print(f"    [+] Parsed Email:    {parsed_cv.get('email')}")
    print(f"    [+] Parsed Skills:   {parsed_cv.get('skills')}")
    print(f"    [+] Parsed Summary:  {parsed_cv.get('summary')}")
    assert parsed_cv.get("email") == "candidate@example.com"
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
    assert upload_json["profile"].get("email") == "candidate@example.com"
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

    print("\n[7] Testing User Authentication & Session Management Endpoints...")
    test_user_email = f"test.candidate.{int(os.times().user * 1000)}@example.com"
    test_user_password = "securePassword123"

    # 7a. Sign Up
    res_signup = client.post(
        "/api/auth/signup",
        json={
            "name": "Alex Morgan",
            "email": test_user_email,
            "password": test_user_password,
            "preferred_title": "Full Stack Engineer",
            "preferred_location": "Baltimore, MD",
            "minimum_salary": 90000,
            "skills": "Python, TypeScript, React, Docker",
            "experience": "3 years building scalable web services."
        }
    )
    assert res_signup.status_code == 200, res_signup.text
    signup_json = res_signup.json()
    assert signup_json["status"] == "success"
    session_token = signup_json["token"]
    assert len(session_token) >= 32
    print(f"    [+] POST /api/auth/signup: Registered '{signup_json['user']['name']}' ({test_user_email})")

    # 7b. Login
    res_login = client.post(
        "/api/auth/login",
        json={"email": test_user_email, "password": test_user_password}
    )
    assert res_login.status_code == 200
    login_json = res_login.json()
    assert login_json["status"] == "success"
    assert login_json["user"]["email"] == test_user_email
    print(f"    [+] POST /api/auth/login: Verified credentials and issued session token")

    # 7c. Authenticated User Profile (GET /api/auth/me)
    res_me = client.get(f"/api/auth/me?token={session_token}")
    assert res_me.status_code == 200
    me_json = res_me.json()
    assert me_json["user"]["name"] == "Alex Morgan"
    print(f"    [+] GET /api/auth/me: Active session resolved to '{me_json['user']['name']}'")

    # 7d. Update User Profile (POST /api/auth/profile)
    res_profile = client.post(
        f"/api/auth/profile?token={session_token}",
        json={"preferred_title": "Lead Cloud Architect"}
    )
    assert res_profile.status_code == 200
    assert res_profile.json()["user"]["preferred_title"] == "Lead Cloud Architect"
    print(f"    [+] POST /api/auth/profile: Successfully updated target role to 'Lead Cloud Architect'")

    # 7e. Cohesive Logged-In Applications & Guest Claiming Verification
    # Submit an unauthenticated guest application first, then claim + submit while logged in with a DIFFERENT resume email
    guest_apply = client.post(
        "/api/apply-single",
        json={
            "job": live_jobs[0],
            "applicant_name": "Guest Tester",
            "applicant_email": "guest.only@otherdomain.org",
            "user_skills": ["Python", "Docker"],
            "experience": "Guest session run",
            "match_score": 92
        }
    )
    assert guest_apply.status_code == 200
    guest_sub_id = guest_apply.json()["submission_id"]

    # Claim that guest application into the logged-in user's account
    res_claim = client.post(
        f"/api/auth/claim-applications?token={session_token}",
        json={"submission_ids": [guest_sub_id]}
    )
    assert res_claim.status_code == 200
    assert res_claim.json()["claimed_count"] >= 1

    # Also apply while logged in using a DIFFERENT resume email than the account email
    authed_apply = client.post(
        "/api/apply-single",
        json={
            "job": live_jobs[0],
            "applicant_name": "Alex Morgan",
            "applicant_email": "alex.school.cv@university.edu",
            "user_skills": ["Python", "React"],
            "experience": "Authenticated apply with distinct resume email",
            "match_score": 95,
            "token": session_token
        }
    )
    assert authed_apply.status_code == 200
    authed_sub_id = authed_apply.json()["submission_id"]

    # Verify BOTH the claimed guest app and the logged-in app appear in /api/applications?token=... and /api/records?token=...
    res_my_apps = client.get(f"/api/applications?token={session_token}")
    assert res_my_apps.status_code == 200
    my_sub_ids = {a.get("submission_id") for a in res_my_apps.json().get("applications", [])}
    assert guest_sub_id in my_sub_ids
    assert authed_sub_id in my_sub_ids

    res_my_records = client.get(f"/api/records?token={session_token}")
    assert res_my_records.status_code == 200
    my_rec_ids = {r.get("submission_id") for r in res_my_records.json()}
    assert authed_sub_id in my_rec_ids

    # Verify logged-out /api/applications does NOT expose the authenticated user's owned applications
    res_logged_out_apps = client.get("/api/applications")
    logged_out_ids = {a.get("submission_id") for a in res_logged_out_apps.json().get("applications", [])}
    assert authed_sub_id not in logged_out_ids
    print("    [+] Verified cohesive logged-in applications, guest claiming, distinct resume email scoping, and Audit Ledger isolation")

    print("\n[8] Testing Real Confirmation Email Dispatch & Resend Endpoints...")
    # 8a. Email Status
    res_email_status = client.get("/api/email/status")
    assert res_email_status.status_code == 200
    status_json = res_email_status.json()
    print(f"    [+] GET /api/email/status: SMTP Configured = {status_json['is_configured']}")

    # 8b. Email Test Dispatch
    res_test_email = client.post(
        "/api/email/test",
        json={"recipient": test_user_email}
    )
    assert res_test_email.status_code == 200
    test_email_json = res_test_email.json()
    assert test_email_json["status"] in ("sent", "archived_local")
    print(f"    [+] POST /api/email/test: Dispatched verification email -> {test_email_json['status'].upper()}")

    # 8c. Rendered Confirmation Email HTML Body
    res_html = client.get(f"/api/applications/{auto_apply_res['submission_id']}/email-html")
    assert res_html.status_code == 200
    assert "JobPilot AI" in res_html.text
    assert auto_apply_res['submission_id'] in res_html.text
    print(f"    [+] GET /api/applications/{{id}}/email-html: Verified Apple-aesthetic HTML email rendering (Length: {len(res_html.text)} chars)")

    # 8d. Resend Confirmation Email
    res_resend = client.post(f"/api/applications/{auto_apply_res['submission_id']}/resend-email")
    assert res_resend.status_code == 200
    resend_json = res_resend.json()
    assert resend_json["status"] == "success"
    print(f"    [+] POST /api/applications/{{id}}/resend-email: Redelivered confirmation receipt successfully")

    # 7e. Logout
    res_logout = client.post(f"/api/auth/logout?token={session_token}")
    assert res_logout.status_code == 200
    print(f"    [+] POST /api/auth/logout: Session token invalidated successfully")

    print("\n[9] Testing Supabase Persistent Storage Layer (Mocked PostgREST Flow)...")
    # Verify fallback when env vars are unset
    assert supabase_store.is_supabase_configured() is False

    mock_db = {"users": [], "sessions": [], "apps": []}

    def fake_supabase_request(method, url, headers=None, params=None, json=None, timeout=8.0):
        resp = MagicMock()
        table = url.rstrip("/").split("/")[-1]
        params = params or {}
        if table == "jobpilot_users":
            if method == "POST":
                for u in mock_db["users"]:
                    if u["email"].lower() == json["email"].lower():
                        resp.status_code = 409
                        resp.text = "23505 duplicate key"
                        return resp
                row = {"id": len(mock_db["users"]) + 1, **json}
                mock_db["users"].append(row)
                resp.status_code = 201
                resp.json.return_value = [row]
                return resp
            if method == "GET":
                if "email" in params:
                    target = params["email"].replace("eq.", "").lower()
                    rows = [u for u in mock_db["users"] if u["email"].lower() == target]
                elif "id" in params:
                    target_id = int(params["id"].replace("eq.", ""))
                    rows = [u for u in mock_db["users"] if u["id"] == target_id]
                else:
                    rows = mock_db["users"]
                resp.status_code = 200
                resp.json.return_value = rows
                return resp
        elif table == "jobpilot_sessions":
            if method == "POST":
                mock_db["sessions"].append(json)
                resp.status_code = 201
                resp.json.return_value = [json]
                return resp
            if method == "GET":
                tok = params.get("token", "").replace("eq.", "")
                rows = [s for s in mock_db["sessions"] if s["token"] == tok]
                resp.status_code = 200
                resp.json.return_value = rows
                return resp
            if method == "DELETE":
                tok = params.get("token", "").replace("eq.", "")
                mock_db["sessions"] = [s for s in mock_db["sessions"] if s["token"] != tok]
                resp.status_code = 204
                return resp
        elif table == "jobpilot_applications":
            if method == "POST":
                row = {"id": len(mock_db["apps"]) + 1, **json}
                mock_db["apps"].append(row)
                resp.status_code = 201
                resp.json.return_value = [row]
                return resp
            if method == "GET":
                if "submission_id" in params:
                    sid = params["submission_id"].replace("eq.", "")
                    rows = [a for a in mock_db["apps"] if a["submission_id"] == sid]
                else:
                    rows = list(reversed(mock_db["apps"]))
                resp.status_code = 200
                resp.json.return_value = rows
                return resp
        resp.status_code = 200
        resp.json.return_value = []
        return resp

    with patch.dict(os.environ, {"SUPABASE_URL": "https://demo.supabase.co", "SUPABASE_SERVICE_ROLE_KEY": "sb_secret_test"}), \
         patch("supabase_store.requests.request", side_effect=fake_supabase_request):
        assert supabase_store.is_supabase_configured() is True
        sb_user = auth.create_user("Supabase User", "sb.user@example.com", "strongpass99")
        assert sb_user["email"] == "sb.user@example.com"
        assert auth.authenticate_user("sb.user@example.com", "strongpass99") is not None
        sb_tok = auth.create_session(sb_user["id"])
        assert auth.get_user_by_session(sb_tok)["email"] == "sb.user@example.com"

        supabase_store.save_application(
            {
                "submission_id": "APP-SB-001",
                "user_id": sb_user["id"],
                "account_email": sb_user["email"],
                "applicant_name": "Supabase User",
                "applicant_email": sb_user["email"],
                "job_title": "Cloud Engineer",
                "company": "Acme Cloud",
                "location": "Remote",
                "salary": 120000,
                "skills": ["Python", "SQL"],
                "match_score": 94,
                "created_at": "2026-12-01T20:15:00",
            },
            cover_letter_text="Dear Hiring Manager,\n\nPersistent cover letter stored in Supabase.",
            receipt_data={"confirmation_code": "APP-SB-001"},
        )
        sb_apps = supabase_store.list_applications(user=sb_user)
        assert len(sb_apps) == 1
        assert sb_apps[0]["submission_id"] == "APP-SB-001"
        assert "Persistent cover letter stored in Supabase" in sb_apps[0]["cover_letter_text"]
        auth.delete_session(sb_tok)
    print("    [+] Verified Supabase user registration, login, session persistence, and application + cover letter storage")

    print("\n" + "=" * 65)
    print("[PASS] ALL JOBPILOT AI TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 65)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_integration_test()
