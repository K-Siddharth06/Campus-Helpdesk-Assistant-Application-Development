# Launch Campus Helpdesk Assistant services in separate PowerShell windows
$Root = Split-Path -Parent $PSScriptRoot

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; python -m src.a2a_specialist.server"
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; python -m src.api.app"
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; python -m streamlit run src/ui/streamlit_app.py --server.port 8501"

Write-Host "Started A2A Specialist (:8001), FastAPI (:8000), and Streamlit UI (http://localhost:8501)."
Write-Host "To also run n8n locally: npx n8n"
