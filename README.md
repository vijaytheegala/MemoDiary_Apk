# MemoDiary Server

This is the backend server for MemoDiary, configured for deployment on Render.com.
It supports both the Web Version (Standard Database) and the Android App (Stateless Mode).

## Functionality
- **API Handling**: Serves `/api/chat`, `/api/transcribe`, `/api/tts`.
- **AI Integration**: Connects to Google Gemini API.
- **Stateless Mode**: Accepts `client_context` in requests to support the Android App, processing logic without persisting user data on the server.

## Deployment Instructions

1.  **Create Render Web Service**:
    - Build Command: `pip install -r requirements.txt`
    - Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

2.  **Environment Variables**:
    Add the following Environment Variables in Render:
    - `GEMINI_API_KEY`: Your Google Gemini API Key.
    - `DB_PATH`: `/tmp/memodiary.db` (Default is fine, as Android users don't use this DB).

3.  **Get URL**:
    - Copy the deployment URL (e.g., `https://memodiary-xyz.onrender.com`).
    - Use this URL to configure the Android App (see `Android app/README.md`).

## Notes on Android Support
When the Android App calls `/api/chat`, it sends the user's history in the request. The server spins up a temporary in-memory database, populates it with the history, processes the request, and returns the response along with any new memory updates (facts, summaries, etc.). No user data from Android users is stored on the server disk.
