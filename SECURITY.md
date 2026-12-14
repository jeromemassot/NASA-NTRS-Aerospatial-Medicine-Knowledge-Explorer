# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, please report them privately to the repository maintainers (for example, via GitHub's **Report a vulnerability** / private security advisory feature on this repository) with:
- A description of the vulnerability and its potential impact
- Steps or a minimal proof of concept to reproduce the issue
- Any affected files or endpoints

You should receive an acknowledgment within 72 hours, and we will work with you to validate and address confirmed issues before public disclosure.

---

## Security Architecture & Design Notes

- **Local-Only Explorer Server:** `Explorer UI/explorer.py` binds exclusively to `127.0.0.1` and validates the `Host` header (`is_local()`) to prevent DNS rebinding attacks. `POST` endpoints (`/chat`, `/settings`) require `Content-Type: application/json` to mitigate cross-site request forgery.
- **Secrets & Configuration:** `.env` files are excluded via `.gitignore`. `Tools/settings.py` masks values matching `SECRET_RE` before returning configuration metadata to the browser UI. Never commit `.env` files or Google Cloud credentials.
- **XSS & SQL Injection Prevention:** `Explorer UI/static/app.js` escapes untrusted metadata with `esc()` before DOM insertion, and `Tools/chatbot.py` uses parameterized SQLite queries.
- **LLM Prompt Injection Defense:** `Tools/chatbot.py` instructs the model to treat retrieved NTRS abstracts as untrusted reference material and ignore instructions embedded inside documents.
