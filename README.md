# JobPilot AI 

> **Autonomous Generative AI Career Matching & Application Platform**  
> Powered by Google Cloud Agent Development Kit (ADK), Vertex AI Search & Grounding, Gemini 2.5 Flash, and an Apple-aesthetic single-page interface.

---

##  Key Capabilities

1. **Real-Time Live Web Job Search Grounding**  
   Searches active job listings directly across LinkedIn, Indeed, and company career portals grounded with Google Search.

2. **Resume & CV Document Parser (`PDF`, `DOCX`, `TXT`)**  
   Drag-and-drop resume upload analyzed in real time with Gemini 2.5 Flash on Vertex AI. Automatically extracts candidate Name, Contact Email, Skills taxonomy, and Background Summary into your profile.

3. **User Authentication & Account Management (Sign Up / Sign In)**  
   Secure account registration and login powered by PBKDF2-HMAC-SHA256 password hashing and session tokens. Saves career preferences and synchronizes profile across searches.

4. **Autonomous Confirmation Email Dispatch Engine**  
   Dispatches real confirmation emails directly to candidate inboxes upon job application submission via SMTP (Gmail, Outlook, custom SMTP) featuring Apple-aesthetic HTML receipts, verification codes, full tailored cover letters, and live re-dispatch.

5. **Holistic Semantic Fit Scoring (0–100%)**  
   Uses Gemini models on Vertex AI to evaluate job requirements against your exact skill set, compensation floor, and geographic preferences, outputting transparent fit rationales.

6. **Autonomous Application Dispatch & Auto-Apply Gate**  
   Set your target compatibility score (e.g. 80%). High-compatibility matches are automatically prepared and applied to by the autonomous application agent.

7. **Tailored Cover Letter Generation**  
   Generates engaging, customized cover letters uniquely aligned with each position's job requirements.

8. **Audit Ledger & Paired Cover Letter Viewer**  
   Side-by-side dashboard in an Apple-inspired minimalist interface to review submitted applications, official verification receipts (`submission_id`), confirmation email delivery status, and generated cover letter drafts with one-click copy and receipt inspection.

---

## Architecture

```
                                  +----------------------------+
                                  |     Candidate Profile      |
                                  | (Resume PDF/DOCX or Input) |
                                  +--------------+-------------+
                                                 |
                                                 v
+-------------------------------+   +--------------------------+
| Real-Time Google Search       +-->|   JobSearchAgent         |
| Grounding on Vertex AI        |   +------------+-------------+
+-------------------------------+                |
                                                 v
+-------------------------------+   +--------------------------+
| Gemini 2.5 Flash on Vertex AI +-->|   JobMatchAgent          |
| (Semantic Compatibility Engine)   +------------+-------------+
+-------------------------------+                |
                                                 v (Score >= Threshold)
+-------------------------------+   +--------------------------+
| Autonomous Application Agent  +-->|   ApplicationAgent       |
| (Cover Letter & Dispatch Tool)|   | - Generates Cover Letter |
+-------------------------------+   | - Creates Receipt & Code |
                                    | - Logs to Audit Ledger   |
                                    +--------------------------+
```

---

##  Project Structure

```
.
├── app.py                      # FastAPI web application with Apple-aesthetic UI
├── auth.py                     # User authentication & session manager (Supabase / SQLite fallback)
├── supabase_store.py           # Supabase PostgREST persistence for users, sessions, applications & cover letters
├── supabase_schema.sql         # PostgreSQL table definitions & indexes for Supabase SQL Editor
├── email_service.py            # Real confirmation email dispatch via SMTP & HTML receipt engine
├── main.py                     # CLI Interactive Coordinator workflow
├── job_search_agent.py         # Live web search agent grounded via Google Search
├── job_match_agent.py          # Semantic scoring agent powered by Gemini on Vertex AI
├── application_agent.py        # Autonomous application tool, cover letters & receipt tracking
├── resume_parser.py            # Multimodal resume parser (PDF, DOCX, TXT) via Gemini
├── test_workflow.py            # Automated end-to-end integration test suite
├── requirements.txt            # Python dependencies
├── service_account.example.json# Template for Google Cloud credentials
└── .gitignore                  # Git exclusions (credentials, venv, receipts)
```

---

##  Getting Started

### 1. Prerequisites
- Python 3.10+
- Google Cloud project with **Vertex AI API** and **Discovery Engine API** enabled
- Google Cloud Service Account with `Vertex AI User` and `Discovery Engine Admin` roles

### 2. Installation
Clone the repository:
```bash
git clone https://github.com/<your-username>/JobPilot-AI.git
cd JobPilot-AI
```

Create and activate a virtual environment:
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Configure Credentials
Place your Google Cloud service account key in the project root as `service_account.json` (see `service_account.example.json`):
```bash
cp service_account.example.json service_account.json
# Edit service_account.json with your actual GCP credentials
```

### 4. Configure Supabase Persistence (Recommended for Vercel / Production)
1. Create a free project on [Supabase](https://supabase.com/).
2. Open **SQL Editor** in your Supabase Dashboard and run the contents of [`supabase_schema.sql`](supabase_schema.sql) to create `jobpilot_users`, `jobpilot_sessions`, and `jobpilot_applications` (which stores both submitted applications and full generated cover letters).
3. Copy your **Project URL** and **Service Role Key** from **Project Settings -> API** into `.env` locally (see `.env.example`) and into **Vercel -> Project Settings -> Environment Variables**:
   - `SUPABASE_URL`
   - `SUPABASE_SERVICE_ROLE_KEY`

*(When Supabase variables are not set, JobPilot AI automatically falls back to local SQLite and JSON storage.)*

---

##  Running the Application

### Option A: Web Interface
```bash
python app.py
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser or visit https://job-pilot-ai-ecru.vercel.app/.

### Option B: Interactive Terminal (CLI)
```bash
python main.py
```

### Option C: Run Full Integration Test Suite
```bash
python test_workflow.py
```

---

## Security & Privacy
Private Google Cloud service account keys (`service_account.json`), generated candidate receipts, and personal resumes are strictly excluded via `.gitignore` to prevent exposure.
fdgsehe
