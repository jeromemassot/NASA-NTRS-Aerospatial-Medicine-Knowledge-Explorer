# Pattern A: Public Landing Page + Global External Load Balancer + IAP

This repository provides a standalone animated landing page at [`landing/index.html`](../landing/index.html) designed for **Pattern A**:

1. **Public Landing Backend (no IAP):**
   - Upload `landing/index.html` to a public Cloud Storage bucket (e.g., `gs://<your-landing-bucket>/index.html`) configured as a **Backend Bucket** on your Global External Application Load Balancer.
   - Route `/` (and `/index.html`) in the Load Balancer URL map to this Backend Bucket.
   - Unauthenticated visitors see the animated Space Medicine landing page without hitting IAP.

2. **IAP-Protected Explorer Backend:**
   - Configure a **Serverless NEG** pointing to the `spatial-medicine-explorer` Cloud Run service, enable **Identity-Aware Proxy (IAP)** on that Backend Service, and restrict Cloud Run ingress to `internal-and-cloud-load-balancing` (removing `allUsers` from Cloud Run once the Load Balancer + IAP are active).
   - Route `/app/*` (with URL rewrite to `/` if using a path prefix, or a separate subdomain like `app.example.com`) to the IAP-protected Cloud Run Backend Service.
   - Update `DEFAULT_APP_URL` in `landing/index.html` (or pass `?app=https://app.example.com`) so clicking **Sign in & Launch Explorer** triggers Google IAP authentication and opens the Explorer UI.
