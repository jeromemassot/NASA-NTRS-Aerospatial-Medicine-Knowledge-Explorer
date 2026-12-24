terraform {
  required_version = ">= 1.5.0"

  backend "gcs" {
    prefix = "terraform"
  }

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}
