"""
main.py

JobPilot AI - Cloud-Native Generative AI Job Matching & Autonomous Application System.
Orchestrated using the Google Cloud Agent Development Kit (ADK),
Vertex AI Search, Gemini Foundation Models, Real-Time Web Search Grounding,
and Automated Job Application Dispatch.
"""

import sys
import os
from typing import List, Dict, Any

from google.adk import Agent
from job_search_agent import JobSearchAgent
from job_match_agent import JobMatchAgent
from application_agent import (
    ApplicationAgent,
    generate_cover_letter_tool,
    auto_apply_job_tool,
)
from resume_parser import parse_resume_content


def build_adk_coordinator_agent() -> Agent:
    """Build the root JobPilot AI Coordinator Agent using Google ADK."""
    return Agent(
        name="jobpilot_coordinator",
        description=(
            "Coordinates job searching across Vertex AI Search & live web feeds, "
            "holistic semantic scoring, cover letter generation, and autonomous "
            "job application dispatch for highly compatible roles."
        ),
        instruction=(
            "You are the JobPilot AI Career Orchestration Assistant. "
            "You help candidates find their best career matches using Vertex AI Search "
            "and live web search grounding, craft tailored cover letters with your native tools, "
            "and automatically submit applications for highly compatible positions."
        ),
        tools=[generate_cover_letter_tool, auto_apply_job_tool],
    )


def collect_user_preferences():
    """Interactive prompt collecting the user's career preferences, search mode, and auto-apply threshold."""
    print("=" * 65)
    print("                         JOBPILOT AI")
    print("      Cloud-Native Generative AI Autonomous Job Platform")
    print("  (Google Cloud Vertex AI Search, Real-Time Web Grounding & ADK)")
    print("=" * 65)

    applicant_name = input("\nEnter your name: ").strip() or "Valued Applicant"
    applicant_email = input("Enter your email: ").strip() or "applicant@example.com"

    resume_path = input("Enter path to your Resume/CV (optional, PDF/DOCX/TXT - press Enter to skip): ").strip()
    user_skills = []
    experience = ""

    if resume_path and os.path.exists(resume_path):
        print("\n[*] Analyzing resume document with Gemini 2.5 Flash on Vertex AI...")
        try:
            with open(resume_path, "rb") as rf:
                parsed = parse_resume_content(rf.read(), os.path.basename(resume_path))
            if parsed.get("name") and applicant_name == "Valued Applicant":
                applicant_name = parsed["name"]
            if parsed.get("email") and applicant_email == "applicant@example.com":
                applicant_email = parsed["email"]
            if parsed.get("skills"):
                user_skills = parsed["skills"]
                print(f"    [+] Extracted Skills ({len(user_skills)}): {', '.join(user_skills[:6])}...")
            if parsed.get("summary"):
                experience = parsed["summary"]
                print(f"    [+] Extracted Summary: {experience}")
            if parsed.get("location"):
                print(f"    [+] Detected Location: {parsed['location']}")
        except Exception as e:
            print(f"    [!] Resume analysis notice: {e}")

    job_title = input("\nWhat job are you looking for? ").strip() or "Software Engineer"
    preferred_location = input("Preferred location: ").strip() or "Remote"

    try:
        raw_salary = input("Minimum salary (numbers only, example 70000): ").strip()
        minimum_salary = int(raw_salary) if raw_salary else 0
    except ValueError:
        print("Invalid salary entered. Using $0 instead.")
        minimum_salary = 0

    if not user_skills:
        skills_input = input(
            "Enter your skills separated by commas (example: Python, SQL, Git): "
        ).strip()
        user_skills = [
            skill.strip()
            for skill in skills_input.split(",")
            if skill.strip()
        ] or ["Python", "Problem Solving"]

    if not experience:
        experience = input(
            "Briefly summarize your background or experience (optional): "
        ).strip()

    print("\nAuto-Apply Setting: Positions meeting or exceeding this compatibility score")
    print("will be automatically applied to by JobPilot AI's Autonomous Agent.")
    raw_thresh = input("Enter Auto-Apply Compatibility Threshold % (e.g. 80, 85, 90 | Default: 80): ").strip()
    try:
        auto_apply_threshold = int(raw_thresh) if raw_thresh else 80
        auto_apply_threshold = max(50, min(100, auto_apply_threshold))
    except ValueError:
        auto_apply_threshold = 80

    return {
        "applicant_name": applicant_name,
        "applicant_email": applicant_email,
        "job_title": job_title,
        "preferred_location": preferred_location,
        "minimum_salary": minimum_salary,
        "user_skills": user_skills,
        "experience": experience,
        "auto_apply_threshold": auto_apply_threshold,
    }


def run_jobpilot_workflow():
    """Execute the end-to-end ADK orchestration flow with autonomous application dispatch."""
    prefs = collect_user_preferences()
    auto_apply_threshold = prefs["auto_apply_threshold"]

    # Step 1: Initialize ADK Coordinator Agent & Agents
    coordinator = build_adk_coordinator_agent()
    search_agent = JobSearchAgent()
    match_agent = JobMatchAgent()
    app_agent = ApplicationAgent()

    # Step 2: Trigger Real-Time Live Web Job Search
    print("\n" + "=" * 65)
    print(f"SEARCH AGENT: Conducting Real-Time Live Web Search for '{prefs['job_title']}' in '{prefs['preferred_location']}'...")
    print("=" * 65)

    jobs = search_agent.search_jobs(
        job_title=prefs["job_title"],
        location=prefs["preferred_location"],
    )

    if not jobs:
        print(f"\nNo active live job postings were found for '{prefs['job_title']}' in '{prefs['preferred_location']}'.")
        return

    print(f"\n[OK] Retrieved {len(jobs)} active live web job posting(s).")

    # Step 3: Trigger Semantic Holistic Scoring with Gemini
    print("\n" + "=" * 65)
    print("MATCH AGENT: Analyzing semantic compatibility with Gemini foundation model...")
    print("=" * 65)

    ranked_jobs = match_agent.rank_jobs(
        jobs=jobs,
        preferred_location=prefs["preferred_location"],
        minimum_salary=prefs["minimum_salary"],
        user_skills=prefs["user_skills"],
    )

    # Step 4: Display Ranked Results
    print("\n" + "=" * 65)
    print("             JOBPILOT AI - SEMANTIC MATCH RESULTS")
    print("=" * 65 + "\n")

    auto_apply_queue = []
    manual_review_queue = []

    for index, item in enumerate(ranked_jobs, start=1):
        job = item["job"]
        score = item["score"]
        reasons = item["reasons"]
        source_badge = job.get("source", "Standard Listing")

        is_auto_apply = score >= auto_apply_threshold
        if is_auto_apply:
            auto_apply_queue.append(item)
        else:
            manual_review_queue.append(item)

        status_tag = "🚀 [AUTO-APPLY TRIGGERED]" if is_auto_apply else "🔍 [MANUAL REVIEW]"

        print(f"#{index} {job['title']} at {job['company']} {status_tag}")
        print(f"  Source:       [{source_badge}]")
        print(f"  Location:     {job['location']}")
        print(f"  Salary:       ${job['salary']:,}")
        print(f"  Skills:       {', '.join(job.get('skills', []))}")
        if job.get("url"):
            print(f"  Posting URL:  {job['url']}")
        print(f"  MATCH SCORE:  {score}%")

        if is_auto_apply:
            print(f"  AUTO-APPLY:   QUALIFIED (Score {score}% >= {auto_apply_threshold}%)")
        else:
            print(f"  AUTO-APPLY:   NOT TRIGGERED (Score {score}% < {auto_apply_threshold}%)")

        if reasons:
            print("  Semantic Match Reasoning:")
            for reason in reasons:
                print(f"    * {reason}")

        print("-" * 65)

    # Step 5: Autonomous Auto-Apply Pipeline for Highly Compatible Jobs
    if auto_apply_queue:
        print("\n" + "=" * 65)
        print("🚀 AUTONOMOUS DISPATCH: AUTOMATICALLY APPLYING TO HIGH MATCHES")
        print("=" * 65)
        print(f"JobPilot AI identified {len(auto_apply_queue)} highly compatible position(s) (Score >= {auto_apply_threshold}%).")
        print("Autonomous Application Agent is generating tailored packages and submitting applications...\n")

        for item in auto_apply_queue:
            job = item["job"]
            score = item["score"]

            print(f"[*] Auto-applying to '{job['title']}' at '{job['company']}' (Match: {score}%)...")
            res = app_agent.auto_apply(
                job=job,
                applicant_name=prefs["applicant_name"],
                applicant_email=prefs.get("applicant_email", ""),
                user_skills=prefs["user_skills"],
                experience=prefs["experience"],
                match_score=score,
            )

            print(f"    [+] Tailored cover letter generated with Gemini on Vertex AI")
            print(f"    [+] Submission Channel: {res['application_record']['submission_channel']}")
            print(f"    [+] Portal Target: {res['portal_url']}")
            print(f"    [+] Confirmation Code: {res['submission_id']}")
            print(f"    [+] Status: {res['application_record']['status']}")
            print(f"    [+] Official Receipt: {res['receipt_file']}")
            print(f"    [+] Letter Draft:     {res['cover_letter_file']}")
            print()

        print(f"[SUCCESS] All {len(auto_apply_queue)} highly compatible job application(s) were submitted automatically!")
        print("Application records and receipts updated in 'jobpilot_applications/application_records.json'.")
    else:
        print("\n" + "=" * 65)
        print(f"[*] No positions reached the {auto_apply_threshold}% compatibility threshold for automatic application.")
        print("=" * 65)

    # Step 6: Offer Manual Application for Moderate Matches (e.g. 60% to threshold-1)
    moderate_matches = [item for item in manual_review_queue if item["score"] >= 60]
    if moderate_matches:
        print(f"\nThere are {len(moderate_matches)} moderate match(es) (Score 60% - {auto_apply_threshold-1}%).")
        gen_input = input(
            "Would you like JobPilot AI to package applications for these moderate matches as well? (y/n): "
        ).strip().lower()

        if gen_input.startswith("y"):
            for item in moderate_matches:
                job = item["job"]
                score = item["score"]
                print(f"\n[*] Packaging application for '{job['title']}' at '{job['company']}'...")
                res = app_agent.auto_apply(
                    job=job,
                    applicant_name=prefs["applicant_name"],
                    applicant_email=prefs.get("applicant_email", ""),
                    user_skills=prefs["user_skills"],
                    experience=prefs["experience"],
                    match_score=score,
                )
                print(f"    [+] Confirmation Code: {res['submission_id']}")
                print(f"    [+] Saved to: {res['cover_letter_file']}")

            print("\nManual review applications generated successfully.")

    print("\n" + "=" * 65)
    print("JobPilot AI cloud-native analysis complete.")
    print("=" * 65)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run_jobpilot_workflow()
