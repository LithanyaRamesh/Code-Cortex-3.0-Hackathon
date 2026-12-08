// Environment-overridable frontend API configuration.
// When served via `python frontend/serve.py`, `/config.js` is dynamically generated
// from the `MAILSHIELD_API_BASE` or `MAILSHIELD_BACKEND_PORT` environment variables.
window.MAILSHIELD_API_BASE = window.MAILSHIELD_API_BASE || "http://127.0.0.1:8001";
