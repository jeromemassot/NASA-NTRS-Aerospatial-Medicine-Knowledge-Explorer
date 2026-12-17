#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <PROJECT_ID> [REGION] [REPO] [SERVICE] [TAG]}"
REGION="${2:-us-central1}"
REPO="${3:-nasa}"
SERVICE="${4:-spatial-medicine-explorer}"
TAG="${5:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d-%H%M%S)}"

IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "Building image ${IMAGE} via Cloud Build..."
gcloud builds submit "${REPO_ROOT}" \
  --project "${PROJECT_ID}" \
  --config "${SCRIPT_DIR}/cloudbuild.yaml" \
  --substitutions "_REGION=${REGION},_REPO=${REPO},_SERVICE=${SERVICE},_TAG=${TAG}"

echo "Deploying ${IMAGE} to Cloud Run service ${SERVICE} (${REGION})..."
gcloud run deploy "${SERVICE}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --image "${IMAGE}" \
  --allow-unauthenticated
