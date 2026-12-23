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

variable "landing_bucket" {
  description = "Public GCS bucket for the Pattern A landing page."
  type        = string
  default     = "nasa_projects_landing"
}

variable "landing_bucket_location" {
  description = "Location for the landing page bucket (multi-region US recommended for Global LB)."
  type        = string
  default     = "US"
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

variable "spanner_instance_id" {
  description = "Cloud Spanner instance ID for the GraphRAG knowledge graph."
  type        = string
  default     = "ntrs-documents"
}

variable "spanner_database_id" {
  description = "Cloud Spanner database ID for the GraphRAG knowledge graph."
  type        = string
  default     = "spatial-medicine"
}

variable "domain_name" {
  description = "Optional custom domain for the HTTPS Load Balancer certificate. Leave empty to use <lb-ip>.sslip.io."
  type        = string
  default     = ""
}

variable "additional_domains" {
  description = "Additional custom domains to attach to the HTTPS Load Balancer via separate Google-managed SSL certificates."
  type        = list(string)
  default     = []
}

variable "iap_user_email" {
  description = "Google account email authorized to access the app through IAP."
  type        = string
  default     = "jerome.massot.78@gmail.com"
}

variable "iap_client_id" {
  description = "OAuth 2.0 Web Client ID for Load Balancer IAP."
  type        = string
  default     = ""
}

variable "iap_client_secret" {
  description = "OAuth 2.0 Web Client Secret for Load Balancer IAP."
  type        = string
  sensitive   = true
  default     = ""
}

variable "agent_engine_id" {
  description = "Vertex AI Agent Engine resource ID used as the persistent session store (created once outside Terraform so updates never destroy sessions)."
  type        = string
  default     = ""
}

variable "session_ttl" {
  description = "Default Vertex AI session expiration TTL (30 days)."
  type        = string
  default     = "2592000s"
}
