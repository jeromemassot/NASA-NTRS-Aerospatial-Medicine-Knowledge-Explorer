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
agents/telemetry

Local observability for the retrieval pipeline: ADK's native OpenTelemetry
spans + a TTFT plugin + correlated logs, persisted to SQLite and served to
frontend/telemetry.html. See agents/README.md "Telemetry".
"""

from .plugin import TelemetryPlugin
from .setup import get_store, init_telemetry, shutdown_telemetry

__all__ = ["TelemetryPlugin", "get_store", "init_telemetry", "shutdown_telemetry"]
