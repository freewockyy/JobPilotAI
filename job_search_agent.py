"""
job_search_agent.py

Job Search Agent powered by:
1. Real-time Live Web Search Grounding via Gemini 2.5 Flash (using verified grounding_chunks)
2. Parallel HTTP Liveness & Active-Posting Verification (rejects 404s, dead links, expired/closed listings)
3. Live open job board API integration (Himalayas, Remotive, Jobicy, Arbeitnow) with HTTP verification
4. Google Cloud Vertex AI Search (optional unstructured data store)
"""

import html as html_lib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse

import requests
from google.oauth2 import service_account
from google import genai
from google.genai import types

from job_match_agent import JobMatchAgent


DEFAULT_PROJECT_ID = "sustained-node-511621-s7"
DEFAULT_VERTEX_LOCATION = "us-central1"
DEFAULT_CREDENTIALS_FILE = "service_account.json"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Phrases on an HTTP 200 page indicating a closed, expired, filled, or soft-404 job listing
DEAD_POSTING_PHRASES = (
    "no longer accepting applications",
    "this job is no longer available",
    "job is no longer available",
    "job has expired",
    "posting has expired",
    "listing has expired",
    "position has been filled",
    "role has been filled",
    "this job has been closed",
    "job posting is closed",
    "this job is closed",
    "this position is closed",
    "this position is no longer open",
    "no longer open for applications",
    "the job you are trying to apply for is no longer available",
    "the job you are looking for doesn't exist",
    "job could not be found",
    "posting you are looking for is not available",
    "page not found",
    "404 not found",
    "404 error",
    "sorry, we couldn't find that page",
)

# URL path/query markers indicating a generic search results page rather than a single job posting
GENERIC_SEARCH_URL_PATTERNS = (
    "/search?",
    "/jobs/search",
    "/q-",
    "jobs?q=",
    "/jobs-search",
    "/cmp/",
)

PLACEHOLDER_URL_MARKERS = (
    "123456789",
    "example.com",
    "placeholder",
    "your-company",
    "localhost",
)


def _strip_html(raw_html: str, max_len: int = 450) -> str:
    """Strip HTML tags and normalize whitespace for clean snippet extraction."""
    text = re.sub(r"<script[^>]*>.*?</script>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]


def _is_generic_search_url(url: str) -> bool:
    """Return True when the URL looks like a search index page instead of a specific job posting."""
    low = url.lower()
    if any(pat in low for pat in GENERIC_SEARCH_URL_PATTERNS):
        return True
    parsed = urlparse(low)
    # Bare domain or shallow /jobs listing without job slug/id
    path = parsed.path.rstrip("/")
    if path in ("", "/jobs", "/careers", "/openings"):
        return True
    return False


def verify_job_url(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Perform a live HTTP check on a job posting URL to ensure it is active and non-dead.

    Resolves redirects (including Vertex AI grounding redirects), requires 2xx HTTP status,
    rejects soft-404 / expired / closed posting text, and classifies direct vs generic pages.
    """
    result: Dict[str, Any] = {
        "is_live": False,
        "final_url": url or "",
        "http_status": None,
        "page_title": "",
        "page_snippet": "",
        "is_direct_posting": False,
        "reason": "Empty URL",
    }

    if not url or not isinstance(url, str):
        return result

    clean_url = url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        result["reason"] = "Invalid URL scheme or host"
        return result

    low_url = clean_url.lower()
    if any(marker in low_url for marker in PLACEHOLDER_URL_MARKERS):
        result["reason"] = "Placeholder or fabricated URL rejected"
        return result

    try:
        resp = requests.get(
            clean_url,
            headers=BROWSER_HEADERS,
            timeout=timeout,
            allow_redirects=True,
            stream=True,
        )
        final_url = resp.url or clean_url
        result["final_url"] = final_url
        result["http_status"] = resp.status_code

        if resp.status_code < 200 or resp.status_code >= 400:
            resp.close()
            result["reason"] = f"HTTP {resp.status_code}"
            return result

        # Check final URL after redirect (in case grounding redirect resolved to a 404/placeholder/homepage)
        final_low = final_url.lower()
        final_parsed = urlparse(final_low)
        if any(marker in final_low for marker in PLACEHOLDER_URL_MARKERS):
            resp.close()
            result["reason"] = "Redirected to placeholder URL"
            return result
        if any(err_tok in final_parsed.path for err_tok in ("/404", "/not-found", "/error", "/expired")):
            resp.close()
            result["reason"] = f"Redirected to error path ({final_parsed.path})"
            return result

        # Read up to 64KB from stream for fast expired/soft-404 inspection
        chunks = []
        total = 0
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                chunks.append(chunk)
                total += len(chunk)
                if total >= 65536:
                    break
        resp.close()
        encoding = resp.encoding or "utf-8"
        body_text = b"".join(chunks).decode(encoding, errors="replace")
        body_low = body_text.lower()

        title_match = re.search(r"<title[^>]*>(.*?)</title>", body_text, flags=re.IGNORECASE | re.DOTALL)
        page_title = html_lib.unescape(re.sub(r"\s+", " ", title_match.group(1)).strip()) if title_match else ""
        result["page_title"] = page_title[:180]
        title_low = page_title.lower()

        if any(tok in title_low for tok in ("404", "page not found", "not found", "job expired", "access denied")):
            result["reason"] = f"Dead page title: {page_title[:60]}"
            return result

        for phrase in DEAD_POSTING_PHRASES:
            if phrase in body_low:
                result["reason"] = f"Closed/expired posting indicator: '{phrase}'"
                return result

        # Extract a clean snippet (prefer meta description or visible text)
        meta_desc = re.search(
            r'<meta[^>]+(?:name=["\']description["\']|property=["\']og:description["\'])[^>]+content=["\']([^"\']+)["\']',
            body_text,
            flags=re.IGNORECASE,
        )
        snippet = html_lib.unescape(meta_desc.group(1).strip()) if meta_desc else _strip_html(body_text, 320)
        result["page_snippet"] = snippet[:320]
        result["is_live"] = True
        result["is_direct_posting"] = not _is_generic_search_url(final_url)
        result["reason"] = "Verified HTTP 200 Active"
        return result

    except requests.RequestException as exc:
        result["reason"] = f"Request failed: {type(exc).__name__}"
        return result


def verify_jobs_batch(jobs: List[Dict[str, Any]], max_workers: int = 8) -> List[Dict[str, Any]]:
    """Verify a list of job dicts in parallel and return only verified live, active listings."""
    if not jobs:
        return []

    verified: List[Dict[str, Any]] = []
    seen_urls = set()

    with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
        future_map = {pool.submit(verify_job_url, job.get("url", "")): job for job in jobs}
        for future in as_completed(future_map):
            job = future_map[future]
            check = future.result()
            if not check.get("is_live"):
                continue

            final_url = check["final_url"]
            if final_url in seen_urls:
                continue
            seen_urls.add(final_url)

            enriched = dict(job)
            enriched["url"] = final_url
            enriched["link_verified"] = True
            enriched["link_status"] = check.get("http_status", 200)
            enriched["is_direct_posting"] = check.get("is_direct_posting", True)
            enriched["verified_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if not enriched.get("snippet") and check.get("page_snippet"):
                enriched["snippet"] = check["page_snippet"]
            verified.append(enriched)

    # Prefer direct job postings ahead of any fallback index pages
    verified.sort(key=lambda j: (0 if j.get("is_direct_posting") else 1))
    return verified


class JobSearchAgent:
    """Retrieves matching live, verified jobs from Google Search Grounding and open job feeds."""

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
        json_str = (
            os.getenv("GOOGLE_CREDENTIALS_JSON") or
            os.getenv("GCP_SERVICE_ACCOUNT_JSON") or
            os.getenv("GOOGLE_APPLICATION_CREDENTIALS_JSON")
        )
        if json_str:
            info = json.loads(json_str)
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        elif os.path.exists(self.credentials_file):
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

    def _extract_grounding_candidates(self, response: Any) -> List[Dict[str, str]]:
        """Extract real candidate URLs from Gemini Google Search grounding_metadata + response text."""
        candidates: List[Dict[str, str]] = []
        seen = set()

        cand = response.candidates[0] if getattr(response, "candidates", None) else None
        gm = getattr(cand, "grounding_metadata", None) if cand else None
        if gm:
            for chunk in (getattr(gm, "grounding_chunks", None) or []):
                web = getattr(chunk, "web", None)
                uri = getattr(web, "uri", None) if web else None
                title = getattr(web, "title", "") if web else ""
                if uri and uri not in seen:
                    seen.add(uri)
                    candidates.append({"uri": uri, "title": title or ""})

        # Secondary: explicit URLs in response text that aren't already captured
        if getattr(response, "text", None):
            for match in re.findall(r"https?://[^\s\)\]>\"']+", response.text):
                clean = match.rstrip(".,;:")
                if clean not in seen:
                    seen.add(clean)
                    candidates.append({"uri": clean, "title": ""})

        return candidates

    def _structure_verified_grounding_jobs(
        self,
        search_summary: str,
        verified_pages: List[Dict[str, Any]],
        job_title: str,
        location: str,
    ) -> List[Dict[str, Any]]:
        """Use Gemini to convert verified live web pages into structured job dictionaries without inventing URLs."""
        if not verified_pages:
            return []

        pages_context = "\n".join(
            f"- URL: {p['final_url']}\n  Page Title: {p.get('page_title', '')}\n  Live Snippet: {p.get('page_snippet', '')}"
            for p in verified_pages
        )

        prompt = f"""Extract structured active job postings from these VERIFIED LIVE web pages and search findings.

Target Query: '{job_title}' in or near '{location or "Remote / US"}'

Verified Live Web Pages (ONLY use URLs from this exact list):
{pages_context}

Search Findings Context:
{search_summary[:3000]}

Return ONLY a valid JSON list matching this schema:
[
  {{
    "title": "Exact job title",
    "company": "Company name",
    "location": "City, State or Remote",
    "salary": 95000,
    "skills": ["Skill 1", "Skill 2", "Skill 3"],
    "snippet": "1-2 sentence description of requirements and duties",
    "url": "EXACT verified URL from the list above"
  }}
]
Rules:
- EVERY item's "url" MUST match one of the exact Verified Live Web Pages URLs above. Never invent or alter a URL.
- Skip any page that is clearly not an open job listing for '{job_title}'.
- If salary is not stated, estimate a realistic annual base integer (e.g., 90000).
- Return raw JSON only, no markdown fences.
"""
        allowed_urls = {p["final_url"]: p for p in verified_pages}
        try:
            resp = self.genai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            cleaned = (resp.text or "").strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
                cleaned = re.sub(r"\s*```$", "", cleaned)
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                structured: List[Dict[str, Any]] = []
                for idx, item in enumerate(parsed, start=1):
                    u = (item.get("url") or "").strip()
                    if u not in allowed_urls:
                        continue
                    page_meta = allowed_urls[u]
                    structured.append({
                        "id": f"live-web-{idx}",
                        "title": item.get("title") or page_meta.get("page_title") or job_title,
                        "company": item.get("company") or "Hiring Organization",
                        "location": item.get("location") or location or "Remote",
                        "salary": int(item.get("salary") or 85000),
                        "skills": list(item.get("skills") or ["Software Development"]),
                        "snippet": item.get("snippet") or page_meta.get("page_snippet") or "",
                        "url": u,
                        "source": "Real-Time Web Search (Verified)",
                        "link_verified": True,
                        "link_status": page_meta.get("http_status", 200),
                        "is_direct_posting": page_meta.get("is_direct_posting", True),
                    })
                return structured
        except Exception as exc:
            print(f"[!] Structured grounding extraction notice: {exc}")

        # Fallback: construct directly from verified pages if JSON extraction failed
        fallback_list = []
        for idx, page in enumerate(verified_pages, start=1):
            fallback_list.append({
                "id": f"live-web-{idx}",
                "title": page.get("page_title") or job_title,
                "company": urlparse(page["final_url"]).netloc.replace("www.", ""),
                "location": location or "Remote",
                "salary": 85000,
                "skills": [job_title],
                "snippet": page.get("page_snippet") or f"Verified active posting for {job_title}.",
                "url": page["final_url"],
                "source": "Real-Time Web Search (Verified)",
                "link_verified": True,
                "link_status": page.get("http_status", 200),
                "is_direct_posting": page.get("is_direct_posting", True),
            })
        return fallback_list

    def search_realtime_jobs(self, job_title: str, location: str = "", limit: int = 5) -> List[Dict[str, Any]]:
        """Search active live job postings via Gemini Google Search Grounding + live HTTP verification."""
        loc_str = location.strip() if location and location.strip() else "United States or Remote"
        current_year = datetime.now().year

        search_prompt = (
            f"Use Google Search right now to find currently active, open '{job_title}' job postings "
            f"in or near '{loc_str}' posted recently in {current_year}. "
            f"Prioritize direct employer career pages and ATS postings (such as Workday, Greenhouse, Lever, "
            f"Ashby, SmartRecruiters, iCIMS, BuiltIn, USAJOBS, or direct company job pages) rather than "
            f"generic search-results pages. Summarize each matching opening with exact job title, company, "
            f"location, salary if stated, required skills, and brief description."
        )

        verified_jobs: List[Dict[str, Any]] = []

        try:
            response = self.genai_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=search_prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )

            candidates = self._extract_grounding_candidates(response)
            if candidates:
                # Verify all candidate URLs in parallel (resolve grounding redirects + check HTTP 200 + expired checks)
                verified_pages: List[Dict[str, Any]] = []
                seen_final = set()
                with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
                    fut_map = {pool.submit(verify_job_url, c["uri"], 5.0): c for c in candidates[:14]}
                    for fut in as_completed(fut_map):
                        check = fut.result()
                        if not check.get("is_live"):
                            continue
                        f_url = check["final_url"]
                        if f_url in seen_final:
                            continue
                        seen_final.add(f_url)
                        verified_pages.append(check)

                # Prefer direct postings; only keep generic search pages if no direct postings verified
                direct_pages = [p for p in verified_pages if p.get("is_direct_posting")]
                chosen_pages = direct_pages if direct_pages else verified_pages

                if chosen_pages:
                    verified_jobs = self._structure_verified_grounding_jobs(
                        search_summary=response.text or "",
                        verified_pages=chosen_pages[: max(limit, 6)],
                        job_title=job_title,
                        location=loc_str,
                    )
        except Exception as e:
            print(f"[!] Live web search notice: {e}")

        # Supplement with live verified open job board feeds if fewer than `limit` live direct postings were found
        if len(verified_jobs) < limit:
            needed = limit - len(verified_jobs)
            existing_urls = {j.get("url") for j in verified_jobs}
            board_jobs = self._search_open_job_board_api(job_title, location=location, limit=needed + 3)
            for bj in board_jobs:
                if bj.get("url") not in existing_urls:
                    verified_jobs.append(bj)
                    existing_urls.add(bj.get("url"))
                if len(verified_jobs) >= limit:
                    break

        return verified_jobs[:limit]

    @staticmethod
    def _matches_query(title: str, body: str, query_terms: List[str]) -> bool:
        """Require strong title/role alignment so unrelated roles are filtered out."""
        stop = {"a", "an", "the", "and", "or", "in", "of", "for", "with", "at"}
        meaningful = [t for t in query_terms if t not in stop and len(t) > 1]
        if not meaningful:
            return True
        title_low = (title or "").lower()
        full_low = f"{title_low} {(body or '').lower()}"
        title_hits = sum(1 for t in meaningful if t in title_low)
        full_hits = sum(1 for t in meaningful if t in full_low)
        # At least one core keyword must appear in the job title, and all/most in title+body
        return title_hits >= 1 and full_hits >= len(meaningful)

    @staticmethod
    def _parse_salary(min_sal: Any, max_sal: Any, fallback: int = 90000) -> int:
        try:
            hi = int(float(max_sal)) if max_sal else 0
            lo = int(float(min_sal)) if min_sal else 0
            val = hi or lo
            if 20000 <= val <= 900000:
                return val
        except (TypeError, ValueError):
            pass
        return fallback

    def _search_open_job_board_api(self, job_title: str, location: str = "", limit: int = 5) -> List[Dict[str, Any]]:
        """Query live public job board feeds in parallel (Himalayas, Remotive, Jobicy) and verify every URL."""
        candidates: List[Dict[str, Any]] = []
        query_terms = job_title.lower().split()
        loc_low = (location or "").lower().strip()
        now_ts = time.time()

        def fetch_himalayas() -> List[Dict[str, Any]]:
            out = []
            try:
                resp = requests.get("https://himalayas.app/jobs/api?limit=35", headers=BROWSER_HEADERS, timeout=4)
                if resp.status_code == 200:
                    for job in resp.json().get("jobs", []):
                        exp = job.get("expiryDate")
                        if exp and isinstance(exp, (int, float)) and exp < now_ts:
                            continue
                        title = job.get("title", "")
                        excerpt = job.get("excerpt", "") or job.get("description", "")
                        if not self._matches_query(title, excerpt, query_terms):
                            continue
                        locs = job.get("locationRestrictions") or []
                        loc_str = ", ".join(locs[:2]) if locs else "Remote"
                        if loc_low and "remote" not in loc_low and locs:
                            joined = " ".join(locs).lower()
                            if not any(tok in joined for tok in (loc_low, "united states", "usa", "us", "north america", "worldwide", "anywhere")):
                                continue
                        app_url = job.get("applicationLink") or job.get("guid") or ""
                        if app_url:
                            out.append({
                                "id": f"live-himalayas-{len(out)+1}",
                                "title": title,
                                "company": job.get("companyName", "Tech Employer"),
                                "location": loc_str,
                                "salary": self._parse_salary(job.get("minSalary"), job.get("maxSalary")),
                                "skills": (job.get("categories") or ["Software Development"])[:5],
                                "snippet": _strip_html(excerpt or f"Active role: {title} at {job.get('companyName')}.", 260),
                                "url": app_url,
                                "source": "Himalayas Live Feed (Verified)",
                            })
            except Exception as e:
                print(f"[!] Himalayas API note: {e}")
            return out

        def fetch_remotive() -> List[Dict[str, Any]]:
            out = []
            try:
                q_enc = requests.utils.quote(job_title)
                resp = requests.get(f"https://remotive.com/api/remote-jobs?search={q_enc}&limit=15", headers=BROWSER_HEADERS, timeout=4)
                if resp.status_code == 200:
                    for job in resp.json().get("jobs", []):
                        title = job.get("title", "")
                        desc = job.get("description", "")
                        if not self._matches_query(title, desc, query_terms):
                            continue
                        req_loc = job.get("candidate_required_location", "Remote")
                        if loc_low and "remote" not in loc_low:
                            rl = req_loc.lower()
                            if not any(tok in rl for tok in (loc_low, "usa", "united states", "north america", "worldwide", "anywhere")):
                                continue
                        url = job.get("url", "")
                        if url:
                            out.append({
                                "id": f"live-remotive-{len(out)+1}",
                                "title": title,
                                "company": job.get("company_name", "Hiring Company"),
                                "location": req_loc or "Remote",
                                "salary": 95000,
                                "skills": (job.get("tags") or ["Software Engineering"])[:5],
                                "snippet": _strip_html(desc or f"Active role via Remotive: {title}.", 260),
                                "url": url,
                                "source": "Remotive Live Feed (Verified)",
                            })
            except Exception as e:
                print(f"[!] Remotive API note: {e}")
            return out

        def fetch_jobicy() -> List[Dict[str, Any]]:
            out = []
            try:
                resp = requests.get("https://jobicy.com/api/v2/remote-jobs?count=20", headers=BROWSER_HEADERS, timeout=4)
                if resp.status_code == 200:
                    for job in resp.json().get("jobs", []):
                        title = job.get("jobTitle", "")
                        excerpt = job.get("jobExcerpt", "")
                        if not self._matches_query(title, excerpt, query_terms):
                            continue
                        geo = job.get("jobGeo", "Remote")
                        if loc_low and "remote" not in loc_low:
                            gl = geo.lower()
                            if not any(tok in gl for tok in (loc_low, "usa", "united states", "north america", "anywhere")):
                                continue
                        url = job.get("url", "")
                        if url:
                            out.append({
                                "id": f"live-jobicy-{len(out)+1}",
                                "title": title,
                                "company": job.get("companyName", "Tech Employer"),
                                "location": geo,
                                "salary": self._parse_salary(job.get("salaryMin"), job.get("salaryMax")),
                                "skills": (job.get("jobIndustry") or ["Engineering"])[:5],
                                "snippet": _strip_html(excerpt or f"Active listing: {title}.", 260),
                                "url": url,
                                "source": "Jobicy Live Feed (Verified)",
                            })
            except Exception as e:
                print(f"[!] Jobicy API note: {e}")
            return out

        with ThreadPoolExecutor(max_workers=3) as pool:
            for fut in as_completed([pool.submit(fetch_himalayas), pool.submit(fetch_remotive), pool.submit(fetch_jobicy)]):
                candidates.extend(fut.result())

        # Arbeitnow fallback only if we still need more candidates
        if len(candidates) < limit:
            try:
                resp = requests.get("https://www.arbeitnow.com/api/job-board-api", headers=BROWSER_HEADERS, timeout=4)
                if resp.status_code == 200:
                    for job in resp.json().get("data", [])[:80]:
                        title = job.get("title", "")
                        desc = job.get("description", "")
                        if not self._matches_query(title, desc, query_terms):
                            continue
                        url = job.get("url", "")
                        if url:
                            candidates.append({
                                "id": f"live-arbeitnow-{len(candidates)+1}",
                                "title": title,
                                "company": job.get("company_name", "Global Tech"),
                                "location": job.get("location") or ("Remote" if job.get("remote") else "Various"),
                                "salary": 85000,
                                "skills": (job.get("tags") or ["Software Development"])[:5],
                                "snippet": _strip_html(desc or f"Active listing: {title}.", 260),
                                "url": url,
                                "source": "Arbeitnow Live Feed (Verified)",
                            })
                        if len(candidates) >= limit * 2:
                            break
            except Exception as e:
                print(f"[!] Arbeitnow API note: {e}")

        # Run live HTTP verification across top candidates in parallel
        verified = verify_jobs_batch(candidates[: max(limit * 3, 10)])
        return verified[:limit]

    def search_jobs(
        self,
        job_title: str,
        location: str = "",
        limit: int = 5,
        mode: str = "live"
    ) -> List[Dict[str, Any]]:
        """Search current live, verified active job listings via Gemini Google Search Grounding + live feed fallback.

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
