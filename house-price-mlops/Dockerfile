# ── Stage: Python 3.10 base image ───────────────────────────────────────────
FROM python:3.10-slim

# ── Set working directory inside the container ──────────────────────────────
WORKDIR /app

# ── Copy requirements first (for better Docker cache) ───────────────────────
COPY requirements.txt .

# ── Install Python dependencies ─────────────────────────────────────────────
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy the rest of the project files ──────────────────────────────────────
COPY . .

# ── Expose port 8000 for the FastAPI server ─────────────────────────────────
EXPOSE 8000

# ── Start the FastAPI server with uvicorn ───────────────────────────────────
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
