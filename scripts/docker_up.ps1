# Helper script to validate Docker Engine readiness and launch UpLiftIQ via Docker Compose
$ErrorActionPreference = "Stop"

$dockerBin = "C:\Users\Raj Vardhan Rai\AppData\Local\Programs\DockerDesktop\resources\bin"
if (Test-Path $dockerBin) {
    $env:PATH = "$dockerBin;$env:PATH"
}

Write-Host "Checking Docker Engine..." -ForegroundColor Cyan
docker info --format "Docker Engine {{.ServerVersion}} is running." | Out-Host
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker Engine is not running. Open Docker Desktop from the Start Menu and wait until it says 'Engine running'."
}

Write-Host "Validating docker-compose.yml..." -ForegroundColor Cyan
docker compose config --quiet

Write-Host "Building and starting UpLiftIQ (mlflow, api, ui)..." -ForegroundColor Cyan
docker compose up -d --build --wait

docker compose ps
Write-Host ""
Write-Host "UpLiftIQ is live:" -ForegroundColor Green
Write-Host "  Streamlit UI : http://localhost:8501"
Write-Host "  FastAPI Docs : http://localhost:8000/docs"
Write-Host "  MLflow UI    : http://localhost:5000"
