provider "google" {
  project               = var.project_id
  region                = var.region
  user_project_override = true
  billing_project       = var.project_id
}

data "google_project" "current" {
  project_id = var.project_id
}

locals {
  required_apis = [
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "aiplatform.googleapis.com",
    "storage.googleapis.com",
    "compute.googleapis.com",
    "iap.googleapis.com",
    "cloudtrace.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com",
    "modelarmor.googleapis.com",
    "dlp.googleapis.com",
  ]
  lb_domain = var.domain_name != "" ? var.domain_name : "${replace(google_compute_global_address.lb_ip.address, ".", "-")}.sslip.io"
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

resource "google_project_iam_member" "spanner_reader" {
  project = var.project_id
  role    = "roles/spanner.databaseReader"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_project_iam_member" "firestore_viewer" {
  project = var.project_id
  role    = "roles/datastore.viewer"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_project_iam_member" "cloudtrace_agent" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_project_iam_member" "monitoring_metric_writer" {
  project = var.project_id
  role    = "roles/monitoring.metricWriter"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_project_iam_member" "logging_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

resource "google_project_iam_member" "modelarmor_user" {
  project = var.project_id
  role    = "roles/modelarmor.user"
  member  = "serviceAccount:${google_service_account.cloudrun.email}"
}

# ---------------- Model Armor + Cloud DLP PHI Redaction Templates ----------------

resource "google_data_loss_prevention_inspect_template" "phi_inspect" {
  parent       = "projects/${var.project_id}/locations/${var.region}"
  display_name = "${var.service_name}-phi-inspect"
  description  = "Detects PHI/PII infoTypes in chat prompts, retrieved context, and model responses."

  inspect_config {
    min_likelihood = "POSSIBLE"

    dynamic "info_types" {
      for_each = [
        "PERSON_NAME",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "US_SOCIAL_SECURITY_NUMBER",
        "DATE_OF_BIRTH",
        "MEDICAL_RECORD_NUMBER",
        "STREET_ADDRESS",
        "IP_ADDRESS",
      ]
      content {
        name = info_types.value
      }
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_data_loss_prevention_deidentify_template" "phi_redact" {
  parent       = "projects/${var.project_id}/locations/${var.region}"
  display_name = "${var.service_name}-phi-redact"
  description  = "Redacts detected PHI/PII infoTypes with [INFO_TYPE] placeholders."

  deidentify_config {
    info_type_transformations {
      transformations {
        primitive_transformation {
          replace_with_info_type_config = true
        }
      }
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_model_armor_template" "phi_redaction" {
  project     = var.project_id
  location    = var.region
  template_id = "${var.service_name}-phi-redaction"

  filter_config {
    pi_and_jailbreak_filter_settings {
      filter_enforcement = "ENABLED"
      confidence_level   = "MEDIUM_AND_ABOVE"
    }

    malicious_uri_filter_settings {
      filter_enforcement = "ENABLED"
    }

    sdp_settings {
      advanced_config {
        inspect_template    = google_data_loss_prevention_inspect_template.phi_inspect.id
        deidentify_template = google_data_loss_prevention_deidentify_template.phi_redact.id
      }
    }
  }

  template_metadata {
    enforcement_type = "INSPECT_AND_BLOCK"
  }

  depends_on = [google_project_service.apis]
}

# ---------------- Cloud Run Service (behind Global LB + IAP) ----------------

resource "google_cloud_run_v2_service" "app" {
  project  = var.project_id
  name     = var.service_name
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"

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
        name  = "GRAPHRAG_DB_PATH"
        value = "/tmp/graphrag_sessions.db"
      }
      env {
        name  = "SPANNER_INSTANCE_ID"
        value = var.spanner_instance_id
      }
      env {
        name  = "SPANNER_DATABASE_ID"
        value = var.spanner_database_id
      }
      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "true"
      }
      env {
        name  = "READ_ONLY_SETTINGS"
        value = "1"
      }
      env {
        name  = "TELEMETRY_ENABLED"
        value = "true"
      }
      env {
        name  = "TELEMETRY_CAPTURE_CONTENT"
        value = "true"
      }
      env {
        name  = "MODEL_ARMOR_LOCATION"
        value = var.region
      }
      env {
        name  = "MODEL_ARMOR_TEMPLATE"
        value = google_model_armor_template.phi_redaction.name
      }
      env {
        name  = "AGENT_ENGINE_ID"
        value = var.agent_engine_id
      }
      env {
        name  = "AGENT_ENGINE_LOCATION"
        value = var.region
      }
      env {
        name  = "SESSION_TTL"
        value = var.session_ttl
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
    google_project_iam_member.spanner_reader,
    google_project_iam_member.firestore_viewer,
    google_project_iam_member.cloudtrace_agent,
    google_project_iam_member.monitoring_metric_writer,
    google_project_iam_member.logging_writer,
    google_project_iam_member.modelarmor_user,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "iap_invoker" {
  project    = var.project_id
  location   = var.region
  name       = google_cloud_run_v2_service.app.name
  role       = "roles/run.invoker"
  member     = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-iap.iam.gserviceaccount.com"
  depends_on = [google_compute_backend_service.app_backend]
}

# ---------------- Public Landing Bucket (Pattern A) ----------------

resource "google_storage_bucket" "landing" {
  project                     = var.project_id
  name                        = var.landing_bucket
  location                    = var.landing_bucket_location
  uniform_bucket_level_access = true
  force_destroy               = true

  website {
    main_page_suffix = "index.html"
  }

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "landing_public" {
  bucket = google_storage_bucket.landing.name
  role   = "roles/storage.objectViewer"
  member = "allUsers"
}

resource "google_storage_bucket_object" "landing_index" {
  name           = "index.html"
  bucket         = google_storage_bucket.landing.name
  source         = "${path.module}/../../landing/index.html"
  source_md5hash = filemd5("${path.module}/../../landing/index.html")
  content_type   = "text/html; charset=utf-8"
  cache_control  = "no-cache"
}

resource "google_compute_backend_bucket" "landing" {
  project     = var.project_id
  name        = "${var.service_name}-landing-backend"
  bucket_name = google_storage_bucket.landing.name
  enable_cdn  = true

  depends_on = [google_project_service.apis]
}

# ---------------- Global External Application Load Balancer + IAP ----------------

resource "google_compute_global_address" "lb_ip" {
  project    = var.project_id
  name       = "${var.service_name}-lb-ip"
  depends_on = [google_project_service.apis]
}

resource "google_compute_managed_ssl_certificate" "lb_cert" {
  project = var.project_id
  name    = "${var.service_name}-cert-${substr(md5(local.lb_domain), 0, 8)}"

  managed {
    domains = [local.lb_domain]
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "google_compute_managed_ssl_certificate" "additional_certs" {
  for_each = toset(var.additional_domains)
  project  = var.project_id
  name     = "${var.service_name}-cert-${substr(md5(each.value), 0, 8)}"

  managed {
    domains = [each.value]
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "google_compute_region_network_endpoint_group" "cloudrun_neg" {
  project               = var.project_id
  name                  = "${var.service_name}-neg"
  network_endpoint_type = "SERVERLESS"
  region                = var.region

  cloud_run {
    service = google_cloud_run_v2_service.app.name
  }
}

resource "google_compute_backend_service" "app_backend" {
  project               = var.project_id
  name                  = "${var.service_name}-app-backend"
  load_balancing_scheme = "EXTERNAL_MANAGED"
  protocol              = "HTTP"

  backend {
    group = google_compute_region_network_endpoint_group.cloudrun_neg.id
  }

  iap {
    enabled              = true
    oauth2_client_id     = var.iap_client_id
    oauth2_client_secret = var.iap_client_secret
  }

  depends_on = [google_project_service.apis]
}

resource "google_iap_web_backend_service_iam_member" "authorized_user" {
  project             = var.project_id
  web_backend_service = google_compute_backend_service.app_backend.name
  role                = "roles/iap.httpsResourceAccessor"
  member              = "user:${var.iap_user_email}"
}

resource "google_compute_url_map" "lb" {
  project         = var.project_id
  name            = "${var.service_name}-url-map"
  default_service = google_compute_backend_bucket.landing.id

  host_rule {
    hosts        = ["*"]
    path_matcher = "allpaths"
  }

  path_matcher {
    name            = "allpaths"
    default_service = google_compute_backend_bucket.landing.id

    path_rule {
      paths = ["/app"]
      url_redirect {
        path_redirect          = "/app/"
        redirect_response_code = "MOVED_PERMANENTLY_DEFAULT"
        strip_query            = false
      }
    }

    path_rule {
      paths   = ["/app/*"]
      service = google_compute_backend_service.app_backend.id
      route_action {
        url_rewrite {
          path_prefix_rewrite = "/"
        }
      }
    }
  }
}

resource "google_compute_target_https_proxy" "lb_proxy" {
  project = var.project_id
  name    = "${var.service_name}-https-proxy"
  url_map = google_compute_url_map.lb.id
  ssl_certificates = concat(
    [google_compute_managed_ssl_certificate.lb_cert.id],
    [for cert in google_compute_managed_ssl_certificate.additional_certs : cert.id],
  )
}

resource "google_compute_global_forwarding_rule" "https" {
  project               = var.project_id
  name                  = "${var.service_name}-https-rule"
  load_balancing_scheme = "EXTERNAL_MANAGED"
  target                = google_compute_target_https_proxy.lb_proxy.id
  port_range            = "443"
  ip_address            = google_compute_global_address.lb_ip.id
}

resource "google_compute_url_map" "http_redirect" {
  project = var.project_id
  name    = "${var.service_name}-http-redirect"

  default_url_redirect {
    https_redirect         = true
    redirect_response_code = "MOVED_PERMANENTLY_DEFAULT"
    strip_query            = false
  }
}

resource "google_compute_target_http_proxy" "http_redirect" {
  project = var.project_id
  name    = "${var.service_name}-http-proxy"
  url_map = google_compute_url_map.http_redirect.id
}

resource "google_compute_global_forwarding_rule" "http" {
  project               = var.project_id
  name                  = "${var.service_name}-http-rule"
  load_balancing_scheme = "EXTERNAL_MANAGED"
  target                = google_compute_target_http_proxy.http_redirect.id
  port_range            = "80"
  ip_address            = google_compute_global_address.lb_ip.id
}

# ---------------- Cloud Monitoring Dashboard (Abstracts vs. GraphRAG) ----------------

resource "google_monitoring_dashboard" "chatbot_observability" {
  project = var.project_id
  dashboard_json = jsonencode({
    displayName = "Spatial Medicine — Chatbot Observability (Abstracts & GraphRAG)"
    mosaicLayout = {
      columns = 12
      tiles = [
        {
          width  = 6
          height = 4
          widget = {
            title = "Chat Request Rate by Chat Type & Status"
            xyChart = {
              dataSets = [{
                timeSeriesQuery = {
                  timeSeriesFilter = {
                    filter = "metric.type=\"workload.googleapis.com/spatial_medicine.chat.requests\""
                    aggregation = {
                      alignmentPeriod    = "60s"
                      perSeriesAligner   = "ALIGN_RATE"
                      crossSeriesReducer = "REDUCE_SUM"
                      groupByFields      = ["metric.label.chat_type", "metric.label.status"]
                    }
                  }
                }
                plotType = "LINE"
              }]
            }
          }
        },
        {
          xPos   = 6
          width  = 6
          height = 4
          widget = {
            title = "End-to-End Latency p50 / p95 (ms)"
            xyChart = {
              dataSets = [
                {
                  timeSeriesQuery = {
                    timeSeriesFilter = {
                      filter = "metric.type=\"workload.googleapis.com/spatial_medicine.chat.duration_ms\""
                      aggregation = {
                        alignmentPeriod    = "60s"
                        perSeriesAligner   = "ALIGN_PERCENTILE_50"
                        crossSeriesReducer = "REDUCE_MEAN"
                        groupByFields      = ["metric.label.chat_type"]
                      }
                    }
                  }
                  plotType = "LINE"
                },
                {
                  timeSeriesQuery = {
                    timeSeriesFilter = {
                      filter = "metric.type=\"workload.googleapis.com/spatial_medicine.chat.duration_ms\""
                      aggregation = {
                        alignmentPeriod    = "60s"
                        perSeriesAligner   = "ALIGN_PERCENTILE_95"
                        crossSeriesReducer = "REDUCE_MEAN"
                        groupByFields      = ["metric.label.chat_type"]
                      }
                    }
                  }
                  plotType = "LINE"
                }
              ]
            }
          }
        },
        {
          yPos   = 4
          width  = 6
          height = 4
          widget = {
            title = "Answer TTFT p50 (ms) & LLM TTFT p50 (ms)"
            xyChart = {
              dataSets = [
                {
                  timeSeriesQuery = {
                    timeSeriesFilter = {
                      filter = "metric.type=\"workload.googleapis.com/spatial_medicine.chat.answer_ttft_ms\""
                      aggregation = {
                        alignmentPeriod    = "60s"
                        perSeriesAligner   = "ALIGN_PERCENTILE_50"
                        crossSeriesReducer = "REDUCE_MEAN"
                        groupByFields      = ["metric.label.chat_type"]
                      }
                    }
                  }
                  plotType = "LINE"
                },
                {
                  timeSeriesQuery = {
                    timeSeriesFilter = {
                      filter = "metric.type=\"workload.googleapis.com/spatial_medicine.chat.llm.ttft_ms\""
                      aggregation = {
                        alignmentPeriod    = "60s"
                        perSeriesAligner   = "ALIGN_PERCENTILE_50"
                        crossSeriesReducer = "REDUCE_MEAN"
                        groupByFields      = ["metric.label.chat_type", "metric.label.agent"]
                      }
                    }
                  }
                  plotType = "LINE"
                }
              ]
            }
          }
        },
        {
          xPos   = 6
          yPos   = 4
          width  = 6
          height = 4
          widget = {
            title = "Token Usage Rate by Chat Type & Token Type"
            xyChart = {
              dataSets = [{
                timeSeriesQuery = {
                  timeSeriesFilter = {
                    filter = "metric.type=\"workload.googleapis.com/spatial_medicine.chat.tokens\""
                    aggregation = {
                      alignmentPeriod    = "60s"
                      perSeriesAligner   = "ALIGN_RATE"
                      crossSeriesReducer = "REDUCE_SUM"
                      groupByFields      = ["metric.label.chat_type", "metric.label.token_type"]
                    }
                  }
                }
                plotType = "STACKED_BAR"
              }]
            }
          }
        }
      ]
    }
  })

  depends_on = [google_project_service.apis]
}
