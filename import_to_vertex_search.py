"""
import_to_vertex_search.py

Script to import job data from jobs.json into an unstructured
Vertex AI Search (Discovery Engine) data store using an inline source payload.
"""

import json
import os
import sys
from pathlib import Path
from google.cloud import discoveryengine_v1 as de
from google.oauth2 import service_account
from google.api_core import exceptions


DEFAULT_PROJECT_ID = "sustained-node-511621-s7"
DEFAULT_LOCATION = "global"
DEFAULT_DATA_STORE_ID = "jobpilot-jobs-store"
DEFAULT_CREDENTIALS_FILE = "service_account.json"
DEFAULT_JOBS_FILE = "jobs.json"


def get_credentials():
    """Retrieve Google OAuth credentials from service account file or ADC."""
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", DEFAULT_CREDENTIALS_FILE)
    if os.path.exists(creds_path):
        return service_account.Credentials.from_service_account_file(
            creds_path,
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    # Fall back to default credentials if no file is present
    import google.auth
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return creds


def ensure_data_store(
    project_id: str,
    location: str,
    data_store_id: str,
    credentials
):
    """Ensure that the unstructured Vertex AI Search data store exists; create it if not."""
    client = de.DataStoreServiceClient(credentials=credentials)
    parent = f"projects/{project_id}/locations/{location}/collections/default_collection"
    data_store_name = f"{parent}/dataStores/{data_store_id}"

    try:
        ds = client.get_data_store(name=data_store_name)
        print(f"[OK] Found existing Data Store: {ds.display_name} ({data_store_name})")
        return ds
    except exceptions.NotFound:
        print(f"[*] Data Store '{data_store_id}' not found. Creating unstructured Data Store...")
        data_store = de.DataStore(
            display_name="JobPilot AI Jobs Store",
            industry_vertical=de.IndustryVertical.GENERIC,
            solution_types=[de.SolutionType.SOLUTION_TYPE_SEARCH],
            content_config=de.DataStore.ContentConfig.CONTENT_REQUIRED,
        )
        request = de.CreateDataStoreRequest(
            parent=parent,
            data_store=data_store,
            data_store_id=data_store_id,
        )
        operation = client.create_data_store(request=request)
        print("    Waiting for Data Store creation to complete...")
        ds = operation.result()
        print(f"[OK] Successfully created Data Store: {ds.name}")
        return ds


def build_documents_from_jobs(jobs_file: str):
    """Convert jobs from JSON to Discovery Engine unstructured Document objects."""
    with open(jobs_file, "r", encoding="utf-8") as f:
        jobs = json.load(f)

    documents = []
    for job in jobs:
        job_id = str(job.get("id"))
        title = job.get("title", "")
        company = job.get("company", "")
        location = job.get("location", "")
        salary = job.get("salary", 0)
        skills = job.get("skills", [])
        skills_str = ", ".join(skills)

        # Build natural-language text representation for semantic indexing
        text_content = (
            f"Job Title: {title}\n"
            f"Company: {company}\n"
            f"Location: {location}\n"
            f"Salary: ${salary:,}\n"
            f"Required Skills: {skills_str}\n"
            f"About the Role: {title} position available at {company} in {location}. "
            f"This role requires experience with {skills_str} and offers a base salary of ${salary:,}.\n"
        )

        doc = de.Document(
            id=f"job-{job_id}",
            content=de.Document.Content(
                raw_bytes=text_content.encode("utf-8"),
                mime_type="text/plain",
            ),
            struct_data={
                "id": job_id,
                "title": title,
                "company": company,
                "location": location,
                "salary": salary,
                "skills": skills,
            },
        )
        documents.append(doc)

    return documents


def import_jobs_to_vertex_search(
    project_id: str = DEFAULT_PROJECT_ID,
    location: str = DEFAULT_LOCATION,
    data_store_id: str = DEFAULT_DATA_STORE_ID,
    jobs_file: str = DEFAULT_JOBS_FILE,
):
    """Import jobs into Vertex AI Search data store using inline source payload."""
    credentials = get_credentials()

    print(f"[*] Target Project: {project_id}")
    print(f"[*] Target Location: {location}")
    print(f"[*] Target Data Store: {data_store_id}")
    print(f"[*] Source Jobs File: {jobs_file}")

    # Ensure the data store exists
    ensure_data_store(project_id, location, data_store_id, credentials)

    # Build documents
    documents = build_documents_from_jobs(jobs_file)
    print(f"[*] Prepared {len(documents)} document(s) for inline ingestion.")

    # Target the default branch of the data store
    branch_parent = (
        f"projects/{project_id}/locations/{location}/collections/default_collection/"
        f"dataStores/{data_store_id}/branches/0"
    )

    doc_client = de.DocumentServiceClient(credentials=credentials)

    request = de.ImportDocumentsRequest(
        parent=branch_parent,
        inline_source=de.ImportDocumentsRequest.InlineSource(documents=documents),
        reconciliation_mode=de.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL,
    )

    print(f"[*] Submitting inline document import request...")
    operation = doc_client.import_documents(request=request)
    print(f"    Operation name: {operation.operation.name}")
    print("    Waiting for ingestion operation to complete...")
    response = operation.result()

    print(f"[SUCCESS] Ingestion completed successfully!")
    print(f"    Error samples: {len(response.error_samples)}")
    if response.error_samples:
        for err in response.error_samples:
            print(f"    - Error: {err.message}")

    return {
        "status": "success",
        "project_id": project_id,
        "location": location,
        "data_store_id": data_store_id,
        "imported_count": len(documents),
        "operation_name": operation.operation.name,
    }


if __name__ == "__main__":
    project = os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT_ID)
    location = os.getenv("VERTEX_SEARCH_LOCATION", DEFAULT_LOCATION)
    data_store = os.getenv("VERTEX_SEARCH_DATA_STORE_ID", DEFAULT_DATA_STORE_ID)
    jobs_path = os.getenv("JOBS_FILE", DEFAULT_JOBS_FILE)

    try:
        result = import_jobs_to_vertex_search(
            project_id=project,
            location=location,
            data_store_id=data_store,
            jobs_file=jobs_path,
        )
        print("\nImport Summary:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"\n[ERROR] Ingestion failed: {e}", file=sys.stderr)
        sys.exit(1)
