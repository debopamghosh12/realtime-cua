# realtime-cua

Voice-controlled computer-use agent for Windows that sees the screen, hears the user and acts with sub-second latency. Includes a benchmark against a traditional sequential agent using the same model (Gemini Flash). See [docs/SPEC.md](docs/SPEC.md).

## Setup (Windows, Python 3.11+)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
copy .env.example .env   # then set GEMINI_API_KEY
pytest
```
