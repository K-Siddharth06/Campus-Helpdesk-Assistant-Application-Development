# Launch Campus Helpdesk Assistant A2A Policy Specialist (:8100) and 12-Module Streamlit App (:8501)
$Root = Split-Path -Parent $PSScriptRoot

Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; python -m a2a_specialist.server"
Start-Sleep -Seconds 2
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$Root'; python -m streamlit run app.py --server.port 8501"

Write-Host "Started Campus Helpdesk Assistant A2A Policy Specialist (:8100) and Streamlit UI (http://localhost:8501)."
Write-Host "To also start n8n locally: npx n8n"
