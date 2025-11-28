# Sentimental_Analyzer

Lightweight Flask app that predicts sentiment for input text.

## Quick start (Windows PowerShell)

1. Create a virtual environment (recommended) and activate it:

```powershell
python -m venv .venv
.venv\scripts\activate
```

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Run the app:

```powershell
# If `app.py` runs the Flask app directly
python app.py

# Or, to run with flask if configured
# $env:FLASK_APP = 'app.py'; flask run
```

4. Open the app in your browser at `http://127.0.0.1:5000`.

## Usage

- Paste or type text into the input box and click **Analyze**. The app returns a label, probability, and top contributing features.
- The site defaults to a dark theme; use the top-right theme toggle to switch between themes. Theme preference is saved to `localStorage`.

## Files of interest

- `app.py` — Flask application entry point and routes.
- `templates/` — Jinja2 templates (`base.html`, `index.html`).
- `static/style.css` — Main stylesheet with the dark theme and UI improvements.
- `models/` — Saved model and vectorizer artifacts (`model.joblib`, `vectorizer.joblib`).
- `train.py` — Training script used to create the model (if needed).

## Deployment hints

- A `Procfile` and `render.yaml` are present for simple deployments. Ensure required environment variables (if any) are set on the hosting platform.

