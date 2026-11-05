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

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from job_search_agent import JobSearchAgent
from job_match_agent import JobMatchAgent
from application_agent import ApplicationAgent
from resume_parser import parse_resume_content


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


class ApplySingleRequest(BaseModel):
    job: Dict[str, Any]
    applicant_name: str
    applicant_email: str = Field(default="")
    user_skills: List[str]
    experience: str = ""
    match_score: int = 100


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
      --bg: #fbfbfd;
      --surface: #ffffff;
      --surface-subtle: #f5f5f7;
      --surface-subtle-hover: #ebebee;
      --border: rgba(0, 0, 0, 0.08);
      --border-focus: #0071e3;
      --text-primary: #1d1d1f;
      --text-secondary: #86868b;
      --text-tertiary: #a1a1a6;
      --accent: #0071e3;
      --accent-hover: #0077ed;
      --accent-soft: rgba(0, 113, 227, 0.08);
      --success: #34c759;
      --success-bg: rgba(52, 199, 89, 0.12);
      --warning: #ff9f0a;
      --warning-bg: rgba(255, 159, 10, 0.12);
      --card-shadow: 0 4px 20px rgba(0, 0, 0, 0.03);
      --card-shadow-hover: 0 12px 32px rgba(0, 0, 0, 0.06);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", sans-serif;
      background-color: var(--bg);
      color: var(--text-primary);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    /* Apple-style Frosted Nav */
    nav {
      position: sticky;
      top: 0;
      z-index: 100;
      background: rgba(255, 255, 255, 0.85);
      backdrop-filter: blur(20px);
      -webkit-backdrop-filter: blur(20px);
      border-bottom: 1px solid var(--border);
      padding: 0.85rem 2rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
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
      color: #fff;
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
      border-radius: 12px;
      padding: 3px;
      gap: 3px;
      border: 1px solid var(--border);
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
      background: #ffffff;
      color: var(--text-primary);
      font-weight: 600;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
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
      color: #248a3d;
    }

    .tag-pill {
      font-size: 0.72rem;
      font-weight: 500;
      padding: 0.2rem 0.6rem;
      background: var(--surface-subtle);
      border-radius: 12px;
      color: var(--text-secondary);
      border: 1px solid var(--border);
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

    /* Card Styling */
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 1.75rem;
      box-shadow: var(--card-shadow);
      transition: transform 0.2s ease, box-shadow 0.2s ease;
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
      border: 2px dashed rgba(0, 0, 0, 0.12);
      border-radius: 16px;
      padding: 1.25rem 1rem;
      text-align: center;
      background: var(--surface-subtle);
      cursor: pointer;
      transition: all 0.2s ease;
      margin-bottom: 1.25rem;
      position: relative;
    }

    .upload-zone:hover, .upload-zone.dragover {
      border-color: var(--accent);
      background: rgba(0, 113, 227, 0.03);
    }

    .upload-icon {
      width: 36px;
      height: 36px;
      margin: 0 auto 0.45rem auto;
      color: var(--accent);
      display: flex;
      align-items: center;
      justify-content: center;
      background: rgba(0, 113, 227, 0.08);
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
      color: #248a3d;
      border: 1px solid rgba(52, 199, 89, 0.2);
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
      background: var(--surface);
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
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
      background: #ffffff;
      border: 1px solid rgba(0, 0, 0, 0.15);
      box-shadow: 0 2px 6px rgba(0,0,0,0.15);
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
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 1.5rem;
      margin-bottom: 1.25rem;
      box-shadow: var(--card-shadow);
      transition: box-shadow 0.2s ease, transform 0.2s ease;
    }

    .job-card:hover {
      box-shadow: var(--card-shadow-hover);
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
      color: #248a3d;
      border: 1px solid rgba(52, 199, 89, 0.2);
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
      background: #e8e8ed;
      border-color: rgba(0, 0, 0, 0.15);
    }

    .btn-receipt {
      background: var(--success-bg);
      color: #248a3d;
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
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.15rem;
      cursor: pointer;
      transition: all 0.15s ease;
    }

    .app-item-card:hover {
      background: var(--surface-subtle);
      border-color: rgba(0, 0, 0, 0.15);
    }

    .app-item-card.selected {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px var(--accent-soft);
      background: #ffffff;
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
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 2.25rem 2.5rem;
      box-shadow: 0 8px 30px rgba(0, 0, 0, 0.04);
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
      color: #2c2c2e;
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
      background: var(--surface);
      border-radius: 20px;
      width: 100%;
      max-width: 650px;
      max-height: 85vh;
      overflow-y: auto;
      padding: 2rem;
      box-shadow: 0 20px 48px rgba(0, 0, 0, 0.2);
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
  </style>
</head>
<body>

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
      <span id="applied-count-pill" class="tag-pill" style="display:none; color:#248a3d; background:rgba(52,199,89,0.12)">0 Auto-Applied</span>
      <a class="nav-link" onclick="openRecordsModal()">Audit Ledger</a>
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
              <input type="text" id="applicant_name" class="form-input" value="Shane Marks" required>
            </div>

            <div class="form-group">
              <label class="form-label">Applicant Email</label>
              <input type="email" id="applicant_email" class="form-input" value="shane.marks@example.com" placeholder="your.name@example.com" required>
            </div>

            <div class="form-group">
              <label class="form-label">Target Role</label>
              <input type="text" id="job_title" class="form-input" value="Software Engineer" placeholder="e.g. Python Developer" required>
            </div>

            <div class="form-group">
              <label class="form-label">Preferred Location</label>
              <input type="text" id="preferred_location" class="form-input" value="Baltimore, MD" placeholder="e.g. Baltimore, MD or Remote" required>
            </div>

            <div class="form-group">
              <label class="form-label">Minimum Salary ($ / yr)</label>
              <input type="number" id="minimum_salary" class="form-input" value="75000" step="1000">
            </div>

            <div class="form-group">
              <label class="form-label">Your Skills (Comma Separated)</label>
              <input type="text" id="user_skills" class="form-input" value="Python, SQL, Git, Docker" placeholder="Comma separated" oninput="renderSkillChips(this.value)">
              <div id="skillsPills" class="skills-chips"></div>
            </div>

            <div class="form-group">
              <label class="form-label">Background / Experience Summary</label>
              <textarea id="experience" class="form-textarea" placeholder="B.S. in Computer Science with software development project experience">B.S. in Computer Science with software development project experience</textarea>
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
      <div class="hero" style="margin-bottom: 2rem;">
        <h1>Submitted Applications</h1>
        <p>Review every autonomous application dispatched by JobPilot AI, paired side-by-side with its Gemini-generated cover letter and submission receipt.</p>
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

  <script>
    let currentResults = [];
    let submittedApplications = [];
    let selectedAppIndex = 0;

    // Initial setup
    window.addEventListener('DOMContentLoaded', () => {
      renderSkillChips(document.getElementById('user_skills').value);
      setupDragDrop();
      loadApplications();
    });

    // Tab Navigation Switching
    function switchTab(tabName) {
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
        loadApplications();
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
            <span style="font-size:0.75rem; color:#1b5e20">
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
        statusBox.style.background = '#ffebee';
        statusBox.style.color = '#c62828';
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
        auto_apply_threshold: parseInt(document.getElementById('auto_apply_threshold').value) || 80
      };

      try {
        const resp = await fetch('/api/search-and-apply', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        currentResults = data.jobs || [];

        renderResults(data);
        // Refresh applications ledger count
        loadApplications();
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
            match_score: item.score
          })
        });
        const resData = await resp.json();
        item.auto_applied = true;
        item.submission_id = resData.submission_id;
        item.receipt = resData.application_record;
        item.cover_letter = resData.cover_letter;
        renderResults({ jobs: currentResults });
        loadApplications();
      } catch (err) {
        alert('Failed to package application: ' + err.message);
        btn.innerText = 'Generate Application Package';
        btn.disabled = false;
      }
    }

    // ==================== APPLICATIONS & PAIRED COVER LETTER TAB ====================
    async function loadApplications() {
      try {
        const resp = await fetch('/api/applications');
        const data = await resp.json();
        submittedApplications = data.applications || [];

        // Update nav badge
        const badge = document.getElementById('navAppCount');
        if (badge) {
          badge.innerText = submittedApplications.length;
          if (submittedApplications.length > 0) badge.classList.add('green');
        }

        renderApplicationsList();
        if (submittedApplications.length > 0) {
          selectApplication(0);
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
              <div style="font-size:0.73rem; color:var(--text-secondary); margin-top:0.35rem">
                &#9993; ${escapeHtml(app.applicant_email)}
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
            <strong>Candidate:</strong> ${escapeHtml(app.applicant_name || 'Shane Marks')}
          </div>
          ${app.applicant_email ? `
            <div class="doc-meta-badge">
              <strong>Contact Email:</strong> ${escapeHtml(app.applicant_email)}
            </div>
          ` : ''}
          <div class="doc-meta-badge">
            <strong>Dispatch Channel:</strong> ${escapeHtml(app.submission_channel || 'JobPilot Automated Cloud Gateway')}
          </div>
          <div class="doc-meta-badge" style="background:var(--success-bg); color:#248a3d; border-color:rgba(52,199,89,0.3)">
            <strong>Status:</strong> ${escapeHtml(app.status || 'SUBMITTED')}
          </div>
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

    function goToApplicationLedger(submissionId) {
      switchTab('apps');
      const idx = submittedApplications.findIndex(a => a.submission_id === submissionId);
      if (idx !== -1) {
        selectApplication(idx);
      }
    }

    async function openRecordsModal() {
      try {
        const resp = await fetch('/api/records');
        const records = await resp.json();
        document.getElementById('modalTitle').innerText = 'Application Audit Ledger (Raw JSON)';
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
def search_and_apply(req: SearchApplyRequest):
    """Real-time live web job search, Gemini holistic scoring, and autonomous auto-apply."""
    # 1. Search live web postings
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
def apply_single(req: ApplySingleRequest):
    """Manually trigger application packaging for a specific role."""
    res = app_agent.auto_apply(
        job=req.job,
        applicant_name=req.applicant_name,
        applicant_email=req.applicant_email,
        user_skills=req.user_skills,
        experience=req.experience,
        match_score=req.match_score,
    )
    return res


@app.get("/api/applications")
def get_applications():
    """Retrieve submitted applications paired with their generated cover letters."""
    records_path = Path("jobpilot_applications") / "application_records.json"
    if not records_path.exists():
        return {"status": "success", "applications": [], "count": 0}
    try:
        data = json.loads(records_path.read_text(encoding="utf-8"))
        applications = []
        for rec in reversed(data):
            rec_copy = dict(rec)
            cl_path_str = rec.get("cover_letter_file")
            cl_text = ""
            if cl_path_str:
                p = Path(cl_path_str)
                if not p.exists():
                    p = Path(".") / cl_path_str
                if p.exists():
                    try:
                        cl_text = p.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        cl_text = ""
            rec_copy["cover_letter_text"] = cl_text
            applications.append(rec_copy)
        return {"status": "success", "applications": applications, "count": len(applications)}
    except Exception as e:
        return {"status": "error", "message": str(e), "applications": [], "count": 0}


@app.get("/api/records")
def get_records():
    """Retrieve raw application audit records."""
    records_path = Path("jobpilot_applications") / "application_records.json"
    if not records_path.exists():
        return []
    try:
        return json.loads(records_path.read_text(encoding="utf-8"))
    except Exception:
        return []


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("Starting JobPilot AI Apple-Aesthetic Web Application...")
    print("Access the UI in your browser at: http://127.0.0.1:8000")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=8000)
