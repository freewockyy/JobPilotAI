"""
job_search_agent.py

Job Search Agent powered by:
1. Google Cloud Vertex AI Search (unstructured data store)
2. Real-time Live Web Search Grounding via Gemini 2.5 Flash
3. Live open job board API integration
"""

import json
import os
import re
import urllib.request
import urllib.parse
from typing import List, Dict, Any, Optional

from google.oauth2 import service_account
from google import genai
from google.genai import types

from job_match_agent import JobMatchAgent


DEFAULT_PROJECT_ID = "sustained-node-511621-s7"
DEFAULT_VERTEX_LOCATION = "us-central1"
DEFAULT_CREDENTIALS_FILE = "service_account.json"


class JobSearchAgent:
    """Retrieves matching jobs from Vertex AI Search and/or real-time live web sources."""

    def __init__(
        self,
        job_file: str = "jobs.json",
        project_id: str = None,
        vertex_location: str = None,
        credentials_file: str = None,
    ):
        self.job_file = job_file
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT_ID)
        self.vertex_location = vertex_location or os.getenv("VERTEX_AI_LOCATION", DEFAULT_VERTEX_LOCATION)
        self.credentials_file = credentials_file or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", DEFAULT_CREDENTIALS_FILE)

        self.match_agent = JobMatchAgent(
            project_id=self.project_id,
            credentials_file=self.credentials_file,
        )
        self._init_genai_client()

    def _init_genai_client(self):
        """Initialize Google GenAI client for live web search grounding."""
        if os.path.exists(self.credentials_file):
            creds = service_account.Credentials.from_service_account_file(
                self.credentials_file,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
        else:
            import google.auth
            creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])

        self.genai_client = genai.Client(
            vertexai=True,
            project=self.project_id,
            location=self.vertex_location,
            credentials=creds,
        )

    def load_jobs(self) -> List[Dict[str, Any]]:
        """Load available jobs from local database (used for inspection/fallback)."""
        if not os.path.exists(self.job_file):
            return []
        with open(self.job_file, "r", encoding="utf-8") as file:
            return json.load(file)

    def search_data_store(self, job_title: str) -> List[Dict[str, Any]]:
        """Search the Vertex AI Search data store."""
        jobs = self.match_agent.search_jobs_in_data_store(search_query=job_title)
        for j in jobs:
            j.setdefault("source", "Vertex AI Data Store")
        return jobs

    def search_realtime_jobs(self, job_title: str, location: str = "", limit: int = 4) -> List[Dict[str, Any]]:
        """Search current live job postings in real time via Gemini with Google Search Grounding."""
        loc_str = location if location else "United States or Remote"
        prompt = f"""Search Google for {limit} currently active, open job postings for '{job_title}' in or near '{loc_str}'.
Return ONLY a valid JSON list matching this schema:
[
  {{
    "title": "Exact job title",
    "company": "Company name",
    "location": "City, State or Remote",
    "salary": 85000,
    "skills": ["Skill 1", "Skill 2", "Skill 3"],
    "snippet": "1-2 sentence description of requirements and core duties",
    "url": "application or posting URL if found"
  }}
]
Instructions:
- Ground your search in real, recent job listings on company career sites, LinkedIn, Indeed, or similar.
- If salary is unlisted, provide a realistic estimated market base salary integer (e.g., 80000).
- Do not output any markdown code blocks, prefixes, or explanations—return raw JSON only.
"""

        realtime_jobs = []
        try:
            response = self.genai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )

            if response.text:
                cleaned = response.text.strip()
                # Remove markdown fences if present
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                    cleaned = re.sub(r"\s*```$", "", cleaned)
                data = json.loads(cleaned)
                if isinstance(data, list):
                    for idx, item in enumerate(data, start=1):
                        realtime_jobs.append({
                            "id": f"live-web-{idx}",
                            "title": item.get("title", job_title),
                            "company": item.get("company", "Company (Live Listing)"),
                            "location": item.get("location", loc_str),
                            "salary": int(item.get("salary") or 75000),
                            "skills": list(item.get("skills", [])),
                            "snippet": item.get("snippet", ""),
                            "url": item.get("url", ""),
                            "source": "Real-Time Web Search",
                        })
        except Exception as e:
            print(f"[!] Live web search notice: {e}. Falling back to open live job board API...")
            realtime_jobs = self._search_open_job_board_api(job_title, location, limit)

        return realtime_jobs

    def _search_open_job_board_api(self, job_title: str, location: str = "", limit: int = 4) -> List[Dict[str, Any]]:
        """Fallback to open public live job board API."""
        api_jobs = []
        try:
            url = "https://www.arbeitnow.com/api/job-board-api"
            req = urllib.request.Request(url, headers={"User-Agent": "JobPilot-AI/2.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                query_terms = job_title.lower().split()
                loc_term = location.lower().strip()

                for job in data.get("data", []):
                    title = job.get("title", "")
                    job_loc = job.get("location", "")
                    desc = job.get("description", "")
                    full_text = f"{title} {job_loc} {desc}".lower()

                    if any(term in full_text for term in query_terms):
                        tags = job.get("tags", [])
                        api_jobs.append({
                            "id": f"live-api-{len(api_jobs)+1}",
                            "title": title,
                            "company": job.get("company_name", "Global Tech"),
                            "location": job_loc or ("Remote" if job.get("remote") else "Various"),
                            "salary": 85000,
                            "skills": tags[:5] if tags else ["Software Development", "Problem Solving"],
                            "snippet": f"Active listing via Arbeitnow: {title} at {job.get('company_name')}.",
                            "url": job.get("url", ""),
                            "source": "Live Job Board Feed",
                        })
                        if len(api_jobs) >= limit:
                            break
        except Exception as e:
            print(f"[!] Open job board API note: {e}")

        return api_jobs

    def search_jobs(
        self,
        job_title: str,
        location: str = "",
        limit: int = 5,
        mode: str = "live"
    ) -> List[Dict[str, Any]]:
        """Search current live job listings in real time via Gemini Google Search Grounding.

        Args:
            job_title: Target job title/role.
            location: Optional location preference.
            limit: Maximum number of live postings to retrieve.
            mode: Defaults to 'live' for real-time web search.
        """
        if mode == "live":
            return self.search_realtime_jobs(job_title, location=location, limit=limit)

        # Backwards compatibility if other modes are explicitly requested
        results = []
        if mode in ("store", "all"):
            results.extend(self.search_data_store(job_title))
        if mode in ("live", "all"):
            results.extend(self.search_realtime_jobs(job_title, location=location, limit=limit))
        return results