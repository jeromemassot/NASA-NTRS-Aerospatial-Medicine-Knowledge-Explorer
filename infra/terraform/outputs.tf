output "artifact_registry_repository" {
  description = "Full Artifact Registry Docker repository path."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.nasa.repository_id}"
}

output "service_url" {
  description = "Public Cloud Run service URL."
  value       = google_cloud_run_v2_service.app.uri
}

output "service_account_email" {
  description = "Runtime service account email."
  value       = google_service_account.cloudrun.email
}
