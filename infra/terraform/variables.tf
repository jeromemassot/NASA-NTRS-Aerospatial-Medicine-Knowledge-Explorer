variable "project_id" {
  description = "Google Cloud project ID."
  type        = string
}

variable "region" {
  description = "GCP region for Artifact Registry and Cloud Run."
  type        = string
  default     = "us-central1"
}

variable "vertex_location" {
  description = "Vertex AI location for Gemini and embeddings."
  type        = string
  default     = "us"
}

variable "gcs_bucket" {
  description = "Existing GCS bucket containing the NTRS data and NumPy index."
  type        = string
  default     = "nasa_projects"
}

variable "gcs_data_prefix" {
  description = "Prefix inside the GCS bucket for abstracts.npz and documents.jsonl."
  type        = string
  default     = "ntrs_documents/data"
}

variable "artifact_repo_name" {
  description = "Artifact Registry Docker repository name."
  type        = string
  default     = "nasa"
}

variable "service_name" {
  description = "Cloud Run service name."
  type        = string
  default     = "spatial-medicine-explorer"
}

variable "initial_image" {
  description = "Placeholder image used on initial Terraform apply before the first Cloud Build push."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

variable "semantic_top_k" {
  description = "Default number of abstracts retrieved per question."
  type        = number
  default     = 10
}
