provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  required_apis = [
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "aiplatform.googleapis.com",
    "storage.googleapis.com",
  ]
}

resource "google_project_service" "apis" {
  for_each           = toset(local.required_apis)
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "nasa" {
  project       = var.project_id
  location      = var.region
  repository_id = var.artifact_repo_name
  description   = "Docker images for the NASA NTRS Space Medicine Explorer"
  format        = "DOCKER"

  depends_on = [google_project_service.apis]
}

resource "google_service_account" "cloudrun" {
  project      = var.project_id
  account_id   = "${var.service_name}-sa"
  display_name = "Cloud Run SA for Spatial Medicine Explorer"
}

resource "google_storage_bucket_iam_member" "gcs_reader" {
  bucket = var.gcs_bucket
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_project_iam_member" "vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_cloud_run_v2_service" "app" {
  project  = var.project_id
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.cloudrun.email
    timeout         = "300s"

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    containers {
      image = var.initial_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "2Gi"
        }
      }

      env {
        name  = "INDEX_GCS_URI"
        value = "gs://${var.gcs_bucket}/${var.gcs_data_prefix}/abstracts.npz"
      }
      env {
        name  = "DOCUMENTS_GCS_URI"
        value = "gs://${var.gcs_bucket}/${var.gcs_data_prefix}/documents.jsonl"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.vertex_location
      }
      env {
        name  = "SEMANTIC_TOP_K"
        value = tostring(var.semantic_top_k)
      }
      env {
        name  = "CHAT_DB_PATH"
        value = "/tmp/chat_sessions.db"
      }
      env {
        name  = "READ_ONLY_SETTINGS"
        value = "1"
      }
    }
  }

  # Image updates are handled by the Cloud Build / gcloud deploy script.
  lifecycle {
    ignore_changes = [
      template[0].containers[0].image,
      client,
      client_version,
    ]
  }

  depends_on = [
    google_project_service.apis,
    google_storage_bucket_iam_member.gcs_reader,
    google_project_iam_member.vertex_user,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.app.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
