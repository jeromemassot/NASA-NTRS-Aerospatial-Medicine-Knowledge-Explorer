output "artifact_registry_repository" {
  description = "Full Artifact Registry Docker repository path."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.nasa.repository_id}"
}

output "service_url" {
  description = "Direct Cloud Run service URL (restricted to Load Balancer ingress)."
  value       = google_cloud_run_v2_service.app.uri
}

output "service_account_email" {
  description = "Runtime service account email."
  value       = google_service_account.cloudrun.email
}

output "landing_bucket_url" {
  description = "GCS bucket hosting the Pattern A landing page."
  value       = "gs://${google_storage_bucket.landing.name}"
}

output "load_balancer_ip" {
  description = "Global External Load Balancer static IPv4 address."
  value       = google_compute_global_address.lb_ip.address
}

output "load_balancer_url" {
  description = "Public HTTPS URL for the landing page (and /app/ for the IAP-protected Explorer)."
  value       = "https://${local.lb_domain}/"
}

output "iap_audience" {
  description = "Expected IAP JWT audience for Cloud Run (pass via IAP_AUDIENCE)."
  value       = "/projects/${data.google_project.current.number}/global/backendServices/${google_compute_backend_service.app_backend.generated_id}"
}
