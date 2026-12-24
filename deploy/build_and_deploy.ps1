param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,

    [string]$Region = "us-central1",
    [string]$Repo = "nasa",
    [string]$Service = "spatial-medicine-explorer",
    [string]$Tag = ""
)

$ErrorActionPreference = "Stop"

if (-not $Tag) {
    $gitSha = (git rev-parse --short HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $gitSha) {
        $Tag = $gitSha.Trim()
    } else {
        $Tag = Get-Date -Format "yyyyMMdd-HHmmss"
    }
}

$Image = "$Region-docker.pkg.dev/$ProjectId/$Repo/${Service}:$Tag"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

Write-Host "Building image $Image via Cloud Build..."
gcloud builds submit $RepoRoot `
    --project $ProjectId `
    --config (Join-Path $PSScriptRoot "cloudbuild.yaml") `
    --substitutions "_REGION=$Region,_REPO=$Repo,_SERVICE=$Service,_TAG=$Tag"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$iapAudience = ""
try {
    $tfDir = Join-Path $RepoRoot "infra/terraform"
    $rawAud = (terraform -chdir="$tfDir" output -raw iap_audience 2>$null)
    if ($LASTEXITCODE -eq 0 -and $rawAud -and $rawAud.StartsWith("/projects/")) {
        $iapAudience = $rawAud.Trim()
    }
} catch {}

Write-Host "Deploying $Image to Cloud Run service $Service ($Region)..."
$deployArgs = @(
    "run", "deploy", $Service,
    "--project", $ProjectId,
    "--region", $Region,
    "--image", $Image
)
if ($iapAudience) {
    Write-Host "Attaching IAP_AUDIENCE=$iapAudience"
    $deployArgs += @("--update-env-vars", "IAP_AUDIENCE=$iapAudience")
}
gcloud @deployArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done."
