"""
Copyright 2026 Jerome Massot (jerome.massot.78@gmail.com)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
agents/clients.py

Lazy-initialized Google Cloud clients shared across all tool calls.
Both the Vertex AI genai client and the Spanner database handle are
created once on first access and reused for the lifetime of the process.
"""

"""
agents/export_openapi.py

Writes the backend's live OpenAPI schema to agents/openapi.json — a static
snapshot another project can import into Postman, feed to an OpenAPI client
generator (openapi-typescript, openapi-generator, orval, ...), or just read.
The schema itself is always generated fresh from server.py's route
definitions (see FastAPI's built-in /openapi.json and /docs), so this file
is a point-in-time export, not a hand-maintained spec — re-run it after
changing any route.

Usage:
    python -m agents.export_openapi
"""

import json
from pathlib import Path

from .server import app

OUTPUT_PATH = Path(__file__).parent / "openapi.json"


def main() -> None:
    """
    Write app.openapi() to agents/openapi.json, pretty-printed.
    """
    schema = app.openapi()
    OUTPUT_PATH.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
