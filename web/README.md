# CityBehavEx web app

Interactive comparison UI for CityBehavEx runs. The FastAPI backend turns a
simulation's parquet outputs into JSON plot data (reusing
`citybehavex.reports.comparison`/`network_validation`); the React + Vite
frontend renders it with ECharts, Leaflet, and Mapbox GL.

```text
web/
├── backend/            FastAPI app (`app/`)
│   └── app/             API routers, payload builders, and cache/executor infra
└── frontend/           React + Vite + TS
    └── src/
        ├── pages/      Home, Experiments, Charts, Timeline
        ├── charts/     ECharts option builders + theme
        └── components/ Layout, StvdMap, timeline and summary components
```

## Run

The backend needs FastAPI + uvicorn, which aren't part of the base install
(they're not needed for the CLI/simulation core). From the repository root:

```bash
uv sync --extra web
uv run uvicorn app.main:app --app-dir web/backend --port 8000
```

Start the frontend:

```bash
cd web/frontend
npm install
npm run dev
```

In development, browser API calls default directly to the backend at
`http://127.0.0.1:8000`. To use another backend URL:

```bash
cd web/frontend
VITE_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```

Open http://localhost:5173.

## Launching runs

The **New run** page builds the map for a bounding box and then runs the simulation,
using a template from `web/templates/`. It needs the LLM and aligner servers to be
running already; point to them before starting the backend if they differ from the template:

```bash
CITYBEHAVEX_LLM_URL=http://127.0.0.1:8081 CITYBEHAVEX_LLM_MODEL=Qwen/Qwen2.5-32B-Instruct-AWQ \
CITYBEHAVEX_ALIGNER_URL=http://127.0.0.1:8090 \
uv run uvicorn app.main:app --app-dir web/backend --host 127.0.0.1 --port 8000
```

- One run at a time. The run appears under Experiments as `web_<name>`.
- Runs over the same area share the downloaded map in `data/web/_maps/`; the first one can be slow.
- The endpoints only answer requests addressed to localhost. Do not expose them on a network.
- `data/` must be a writable folder.

## Backend Checks

```bash
uv run pytest tests/test_reports.py
```

## Timeline View

The timeline view (`/experiments/:id/timeline`) uses Mapbox GL JS for
GPU-accelerated per-agent marker updates. To enable it, create
`web/frontend/.env.local`:

```bash
VITE_MAPBOX_TOKEN=pk.your_token_here
```

Restart `npm run dev` after creating or editing this file.

## Endpoints

- `GET /api/experiments[?with_summary=true]`
- `GET /api/experiments/{id}`
- `PATCH /api/experiments/{id}`
- `GET /api/experiments/{id}/charts[?run=<id>&refresh=true]`
- `GET /api/experiments/{id}/charts/{section}[?filter=all&run=<id>&refresh=true]`
- `GET /api/experiments/{id}/metrics-export?format=json[&run=<id>&refresh=true]`
- `GET /api/experiments/{id}/network-validation[?run=<id>&refresh=true]`
- `GET /api/experiments/{id}/home-work[?run=<id>&gender=&age_bracket=&job=&refresh=true]`
- `GET /api/experiments/{id}/timeline/meta[?run=<id>]`
- `GET /api/experiments/{id}/timeline/legs?since=&until=&min_lat=&min_lng=&max_lat=&max_lng=[&run=&max_agents=2000]`
- `GET /api/experiments/{id}/timeline/agents/{uid}[?run=<id>]`
- `GET /api/experiments/{id}/timeline/agents/{uid}/crp[?run=<id>]`
- `GET /api/experiments/{id}/timeline/agents/{uid}/social[?run=<id>]`

## Static Demo

Export endpoint-shaped JSON into the Vite public directory:

```bash
uv run python scripts/export_static_web_demo.py --manifest web/demo_export.yaml
cd web/frontend
VITE_STATIC_DEMO=true VITE_BASE_PATH=/citybehavex/ npm run build
```

The exporter writes `web/frontend/public/demo-data/`. In static mode the
frontend reads those files instead of `/api/...`, uses hash routing for GitHub
Pages deep links, and keeps the regular local API behavior unchanged when
`VITE_STATIC_DEMO` is unset.

The GitHub Pages deployment reads the checked-in `.json.gz` demo payloads in
that directory, so it does not need the private simulation datasets. To refresh
the committed demo data, export it locally and gzip the JSON files before
committing:

```bash
uv run python scripts/export_static_web_demo.py --manifest web/demo_export.yaml
find web/frontend/public/demo-data -type f -name '*.json' -exec gzip -9 {} +
```

## Production

`npm run build` emits `web/frontend/dist`. When that directory exists, the
backend serves it as static files with an SPA fallback, so the app runs from the
backend origin alone.

## Note on the previous Rust/axum backend

An earlier iteration of this backend was rewritten in Rust (axum,
`citybehavex-web`). That rewrite has been reverted in favor of this FastAPI
backend -- fastmob's Python API is the better fit here than driving
`fastmob-rs`/`fastmob-core` directly from Rust.
