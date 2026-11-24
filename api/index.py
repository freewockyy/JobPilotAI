"""
api/index.py

Vercel Serverless Function entry point for JobPilot AI.
Exports the FastAPI app instance for the @vercel/python runtime.
"""

from app import app
