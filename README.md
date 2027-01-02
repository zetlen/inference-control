# inference ![cut-off thought balloon](./assets/logo.svg) control

## a minimal self-hosted AI gateway

`inference-control` replaces Bifrost, LiteLLM, Portkey, or any of the SaaS gateways from Cloudflare and such. Nothing against those tools, they're just not what I needed.

An AI gateway has one job: control the inference requests between its clients and its providers. It needs to give clients configurable keys which control that inference on a few common criteria. It does not need to do much else. Oh, and **it has to be careful with your money.**

To do this job, an AI gateway project has to prioritize:

1. Faithful support for major native LLM wire protocols (Anthropic Messages, OpenAI Chat, Responses, and Embeddings, and Gemini) without format translation
2. Per-key controls: dollar and token budgets, requests-per-minute (RPM), tokens-per-minute (TPM), and concurrency limits, caps on the size of a request and an answer, the backends and models a key may use, and the order in which other backends and models are tried when one fails
3. Real-time observability on cost and remaining budget (Prometheus metrics, call logs, caller budget endpoints, and remaining-budget response headers)

It **does not** have to have, to improvise a list that isn't at all taken from featuresets of competing software, prompt-text guardrails, MCPs, plugins, its own caching that conflicts with provider-native caching, RBAC, ABAC, "Business Units", "Access Profiles", its own concept of agents, a "Prompt Repository", "Edge Control", "Relays" for stuff that isn't inference, a "Policy Flow Builder", "Memory Management", its own "Intelligence Layer", "Context Mesh", or a 25,000LOC web frontend that does CRUD on any of the aforementioned. It does not have to have a UI at all (and I love making UIs!)

All of those features are impressive and some of them are even useful, but the gateway is the wrong place for them to live. Most of those things are already provided by proven enterprise-grade backplane software. In contrast, `inference-control` just does routing, keys, and cost control, so it doesn't need a UI. It is controlled by a JSON REST API, with human-authored fallback and size-cap rules written in [KDL](https://github.com/kdl-org/kdl).

Requests pass through unchanged except for the credential and model name, preserving prompt caching and tool calls. Budget holds are taken transactionally before calls go upstream, so concurrent calls and hang-ups cannot get around a limit. A few features [can overshoot their hold](#hold-and-settlement-limits). Backends are live-checked before acceptance, and no prompt or response text is logged or stored.

See [docs/spec.md](docs/spec.md) for the design rules and invariants. See [openapi.json](openapi.json) for every HTTP endpoint, header allowlist, query parameter, request and response schema, and error shape.

## Run it

`inference-control` needs Postgres and Go 1.27 or newer. On startup, it applies pending database migrations inside an advisory lock.

```sh
export IC_DATABASE_URL=postgres://user:password@localhost/inference_control
export IC_ADMIN_TOKEN=$(openssl rand -hex 32)
export IC_CREDENTIAL_OPENROUTER=...
go run .
```

These commands set the required database URL, administrator token, and backend credential variable, then start the server. `IC_LISTEN` sets the listen address and defaults to `127.0.0.1:8080`.

The variables below enable error reporting for panics and unexpected errors to a Sentry-compatible tracker such as GlitchTip. Without `IC_SENTRY_DSN`, or with a malformed one, the gateway reports nothing.

| Variable | Description |
|---|---|
| `IC_SENTRY_DSN` | Project address (`http` or `https`), formatted as `https://PUBLIC_KEY@HOST/PROJECT_NUMBER` |
| `IC_SENTRY_ENVIRONMENT` | Environment name attached to events, such as `production` |
| `IC_SENTRY_RELEASE` | Release name attached to events; defaults to the binary version |

Reported events contain the log message, error types, stack trace, call ID, backend name, and host name. Error text not written by the gateway is omitted so request text cannot leak. Repeated failures report at most once every 10 minutes.

`GET /healthz` checks Postgres reachability with a 2-second timeout without requiring credentials or calling AI backends. Run `inference-control --version` to print the embedded version string and exit 0 without setting `IC_ADMIN_TOKEN` or `IC_DATABASE_URL`. The version defaults to `dev` and is set at build time with `-ldflags "-X main.version=..."`.

### Upgrade

Each schema migration runs once and is recorded in `schema_versions` inside a single transaction. Stop the old binary before starting a newer one so in-flight calls settle into `/metrics`. A binary refuses to start on a database migrated by a newer version.

Rules do not block features (`web_search`, `images`, `audio`, `pdfs`). Stored rules naming them have no blocking effect, and `PUT /api/rules` rejects `block` lines. Delete `block` lines before uploading rules. A key whose stored rules had only a `block` line is unrestricted until you assign it other rules.

Fallback chains and key restrictions live in [rules](#rules) rather than the older `/api/fallbacks` table or per-key restriction column. When starting against a database from v0.3.0, v0.4.0, v0.4.1, or an untagged commit that still holds those rows, the binary refuses to start and prints the exact `SELECT` and `DROP` or `ALTER` statements to run:

1. Run the printed `SELECT` statement and save the output.
2. Run the printed `DROP` or `ALTER` statement.
3. Start the new binary.
4. Upload the chains and restrictions as KDL via `PUT /api/rules`, and assign rule sets to keys via `PUT /api/keys/{id}/rules`.

v0.5.0 deletes old fallback chains automatically on first start; recover them from a database backup if v0.5.0 has already run.

### Container image

The container image runs as user `65534:65534`, sets `IC_LISTEN=0.0.0.0:8080`, exposes port `8080`, and includes a `HEALTHCHECK` against `/healthz`.

```sh
make image
```

This builds `inference-control:dev` for the local host platform. Pass `VERSION=v0.1.0` and `IMAGE=...` to override the version string and image tag.

```sh
docker buildx build --platform linux/amd64,linux/arm64 --build-arg VERSION=dev .
```

This verifies that the multi-architecture build succeeds for both `linux/amd64` and `linux/arm64`.

## Control it

Every `/api/*` endpoint and `/metrics` requires `Authorization: Bearer $IC_ADMIN_TOKEN`. See [openapi.json](openapi.json) for all endpoints, parameters, request and response schemas, and status codes.

Add a backend by naming an `IC_CREDENTIAL_`-prefixed environment variable, its supported formats, live check models, and fallback price estimate (in dollars per million tokens). `PUT /api/backends/{name}` runs live checks for every format before saving and runs them again daily.

```sh
curl -X PUT localhost:8080/api/backends/openrouter \
  -H "Authorization: Bearer $IC_ADMIN_TOKEN" \
  -d '{
    "base_url": "https://openrouter.ai/api",
    "credential_env": "IC_CREDENTIAL_OPENROUTER",
    "formats": ["anthropic", "responses", "chat", "embeddings"],
    "check_models": {"anthropic": "claude-haiku-5-5", "responses": "gpt-6-luna", "chat": "gpt-6-luna", "embeddings": "text-embedding-3-small"},
    "estimate": {"input": 10, "cache_read": 10, "cache_write": 10, "output": 50},
    "position": 1
  }'
```

This registers OpenRouter after all four format checks pass. Use `"auth": "x-api-key"` for Anthropic (`https://api.anthropic.com`) and `"auth": "x-goog-api-key"` for Gemini (`https://generativelanguage.googleapis.com`). Backends without listed prices use per-model admin `prices`, then another backend's listed price for the same model, then `estimate`. Lower `position` values are tried first when multiple backends serve a model.

Create a key with at least one `usd` or `tokens` limit for `hour`, `day`, `month`, or `total`. The response returns `secret` once.

```sh
curl localhost:8080/api/keys \
  -H "Authorization: Bearer $IC_ADMIN_TOKEN" \
  -d '{
    "name": "interviews",
    "limits": [{"period": "day", "usd": 20}, {"period": "minute", "calls": 60, "tokens": 400000}],
    "models": ["claude-*", "gpt-*"],
    "allow_model_fallback": false,
    "allow_paid_fallback": false,
    "expires_at": "2027-06-30T00:00:00Z"
  }'
```

This mints a key with a daily spend cap and rolling per-minute rate limits. `hour` counts the last 60 minutes and `minute` counts the last 60 seconds. `calls` counts each backend attempt, and `tokens` counts running calls at their maximum possible usage. Keys restricted to `models` cannot invoke tools that choose a model of their own, such as `openrouter:advisor`, `openrouter:fusion`, or `image_generation`. `allow_model_fallback` defaults to `true`. `allow_paid_fallback` defaults to `false`.

### The `inco` command line

`inco` lists keys, shows what a key has spent, and resets a key's limits, through the same admin API. Each release has an `inco` binary for `linux-amd64`, `linux-arm64` and `darwin-arm64`, and a `SHA256SUMS` file.

```sh
curl -fsSLO https://github.com/zetlen/inference-control/releases/latest/download/inco-linux-amd64
curl -fsSL https://github.com/zetlen/inference-control/releases/latest/download/SHA256SUMS | sha256sum -c --ignore-missing
install -m 755 inco-linux-amd64 /usr/local/bin/inco
```

These commands download the newest release of `inco` for one platform, check the download against the release's checksums, and install it. To pin a release, replace `latest/download` with `download/` and its tag, such as `download/v1.2.3`. `go install github.com/zetlen/inference-control/cmd/inco@latest` builds it from source. `inco --version` prints the release a binary was built from.

```sh
export INCO_URL=https://gateway.example.com INCO_TOKEN=$IC_ADMIN_TOKEN
inco keys
inco usage interviews
inco reset interviews
```

These commands point `inco` at a server with the administrator token, and run each command once. `INCO_URL` defaults to `http://127.0.0.1:8080`. A key is named by its id or its name.

`inco reset` calls `POST /api/keys/{id}/reset`. Calls that began before the reset, including calls still running, stop counting against every limit of the key. Their records stay in `/api/calls` and `/metrics`.

### Rules

Fallback chains and named restriction sets live in one [KDL](https://github.com/kdl-org/kdl) document:

```kdl
// Opus drops to Sonnet first. GPT is the last resort, because the prompts were written for Claude.
fallback "anthropic/claude-opus-5-5" {
  try "openrouter/claude-sonnet-5-5"
  try "openrouter/gpt-6.1-terra"
}
fallback default {
  try claude-sonnet-5-5
}

rules interviews {
  max-request-bytes 2_000_000
  max-output-tokens 16_000
  max-in-flight 8
}
```

Upload the document with `--data-binary` so line breaks stay intact:

```sh
curl -X PUT localhost:8080/api/rules \
  -H "Authorization: Bearer $IC_ADMIN_TOKEN" \
  --data-binary @rules.kdl
```

This replaces the stored rules and returns the parsed JSON structure. `GET /api/rules` returns the original KDL text verbatim with comments intact. Quote names containing slashes, and prefix a line with `/-` to comment it out.

Assign a rule set to a key on creation with `"rules": "interviews"`, or update an existing key without rotating its secret:

```sh
curl -X PUT localhost:8080/api/keys/1/rules \
  -H "Authorization: Bearer $IC_ADMIN_TOKEN" \
  -d '"interviews"'
```

This assigns `interviews` to key `1`. Send `null` to clear it. Edits to a rule set apply to every key referencing it, and referenced rule sets cannot be deleted.

#### Restrictions

Restriction violations return HTTP 403 (`max-in-flight` returns HTTP 429). The gateway never mutates a request body to fit a restriction.

- `max-request-bytes` bounds raw request body bytes.
- `max-output-tokens` bounds the whole call across `n` or `candidateCount`, Claude web search turns, conversation compaction summaries, and `fallbacks`. Calls without a positive output cap, calls using OpenRouter-run tools, or calls with unbounded backend tools, unknown plugins, presets, `provider.options`, or non-Claude `fallbacks` are refused. Codex sets no output maximum, so it cannot use a key with this restriction.
- `max-in-flight` caps simultaneous running calls. If the process terminates mid-call, an unsettled row occupies a slot for 31 minutes and counts against a minute token limit for 1 hour.

#### Fallback chains

A `fallback` matches `backend/model`, a model name, `backend/*`, or `default`, with the most specific match winning. Other backends serving the same model are always tried before moving to another model in the chain. Embeddings only fail over to another backend serving the same model.

Failed backends cool down for 30 seconds (honoring integer `Retry-After` up to 5 minutes). Streamed calls wait up to 5 minutes for response headers before failing over; plain calls wait up to the 30-minute call timeout. Multi-turn conversations stick to the last answering backend for 1 hour using an in-memory prefix hash.

### Metrics

`GET /metrics` serves Prometheus text exposition format.

| Metric | Type | Labels | Description |
|---|---|---|---|
| `inference_control_calls_total` | counter | `backend`, `format`, `key`, `status` | Settled calls (`key=""` for backend check calls) |
| `inference_control_tokens_total` | counter | `backend`, `format`, `key`, `kind` | Settled tokens (`input`, `cache_read`, `cache_write`, `cache_write_1h`, `output`) |
| `inference_control_cost_usd_total` | counter | `backend`, `format`, `key`, `estimated` | Settled cost in USD split by `estimated` (`true` or `false`) |
| `inference_control_refusals_total` | counter | `key`, `reason` | In-memory gateway refusals (`budget`, `rate_limit`, `auth`, `permission`, `invalid_request`, `not_found`, `overloaded`, `backend_error`) |
| `inference_control_backend_check_ok` | gauge | `backend` | `1` if the latest check passed, `0` otherwise |
| `inference_control_backend_check_timestamp_seconds` | gauge | `backend` | Unix timestamp in seconds of the latest backend check |

## Call it

Point each client at the gateway with a caller key (`ic-...`):

- **Claude Code:** set `ANTHROPIC_BASE_URL=http://localhost:8080` and `ANTHROPIC_API_KEY` to a key.
- **Codex:** set `base_url = "http://localhost:8080/v1"` and `wire_api = "responses"` on the model provider.
- **OpenAI SDKs (including embeddings):** set `OPENAI_BASE_URL=http://localhost:8080/v1` and `OPENAI_API_KEY` to a key.
- **`agy` (Antigravity CLI):** set `GOOGLE_GEMINI_BASE_URL=http://localhost:8080`, `GEMINI_API_KEY` to a key, and configure a custom model in `~/.gemini/antigravity-cli/settings.json`:

```json
{"modelProvider":"gemini","customModelsConfig":{"customModels":{"helium":{"modelName":"gemini-api://gemini-helium","label":"Gemini Helium"}}}}
```

Run `agy --model helium` to send Gemini requests through the gateway.

See [openapi.json](openapi.json) for `/v1/*` and `/v1beta/*` endpoints, caller inspection routes (`/v1/key`, `/v1/calls`, `/v1/calls/{id}`), authentication headers and `?key=`, forwarded and returned header allowlists, allowed top-level JSON fields, body size and nesting limits, `X-Inference-*` response headers, and refusal shapes.

### Hold and settlement limits

Before forwarding a generation call, the gateway holds the worst-case cost: 1 token per byte of request text, 5,000 tokens per image on Claude or Gemini (50,000 otherwise), the longest allowed output (the model's listed limit such as `outputTokenLimit` on Gemini or `max_tokens` on Anthropic when unset, or 128,000 tokens when unlisted, raised when `top_provider.max_completion_tokens` exceeds it), 1-hour cache write rates, any reachable prompt-size price tier, `candidateCount`, modality rates, `priority`/`fast` multipliers (2x), `flex` at full price, `inference_geo: "us"` (1.1x), `fallbacks`, compaction summaries, and billed search fees. Backend account-level `service_tier` settings are not visible to the gateway, so leave them at the default. Embeddings hold only input body bytes and linked images. `countTokens` holds nothing but still counts toward `calls` and `max-in-flight`.

Settled cost can exceed the pre-call hold in these cases:

- **Unlisted output caps:** A model without a listed output limit writing more than 128,000 tokens, or OpenRouter routing to a provider whose limit exceeds `top_provider.max_completion_tokens`.
- **Web search:** Search result input tokens cannot be bounded in advance. Claude `web_search` holds up to 4,000 output tokens per search (and settles at its held amount on failure without usage); uncapped OpenAI Responses and Chat calls hold for 30 searches; Gemini `googleSearch` holds for 5 search queries. Actual search counts or fees above those estimates overshoot until settlement. On non-cost-reporting backends, `web_fetch`, `code_execution`, and unbounded Gemini server tools (`codeExecution`, `urlContext`, `googleMaps`, `fileSearch`, `computerUse`, `mcpServers`) are refused.
- **External server tools on cost-reporting backends:** Tools such as `image_generation`, `code_interpreter`, `advisor_20260301`, `openrouter:advisor`, `openrouter:fusion`, `openrouter:subagent`, `openrouter:image_generation`, and hosted shell or code tools hold only for the outer call. A key can pass its limit by one round of in-flight calls before the next call is refused.
- **Inline PDFs and compressed documents:** Outside Gemini, inline PDFs and compressed Responses files (`.docx`, `.pptx`, `.xlsx`) hold only for their raw byte size, so multi-page PDFs, compressed text, and OpenRouter's `mistral-ocr` per-page fee can overshoot. On Gemini, inline PDFs hold as one image plus raw bytes rather than the 1,000-page maximum.

## Test it against real backends

`make test` uses fake backends. The live suite sends small calls for each format on each backend (excluding embeddings) using `check_models`, verifying hold bounds, usage parsing (including caller hang-ups), and output limits.

It spends money on real backends. Without `--spend`, it prints the planned calls without sending them:

```sh
IC_ADMIN_TOKEN=... go run ./live
IC_ADMIN_TOKEN=... go run ./live --spend 1.00
```

`--spend` caps a temporary per-backend key that expires after 1 hour and is revoked at the end. `--url` overrides `http://127.0.0.1:8080`, and `--backend` runs one backend only.

Run one call with Codex using:

```sh
IC_KEY=... codex exec -m gpt-6-luna -c model_provider=ic \
  -c 'model_providers.ic={name="ic",base_url="http://127.0.0.1:8080/v1",env_key="IC_KEY",wire_api="responses"}' 'Say hi.'
```

This checks end-to-end Responses routing through the local gateway.

## Release

Push a signed semantic version tag matching `vX.Y.Z` to trigger `.github/workflows/release.yml`:

```sh
git tag -s v0.1.0 -m v0.1.0
git push origin v0.1.0
```

This runs `make test` against Postgres 17, builds and pushes a multi-architecture image to `ghcr.io/zetlen/inference-control:<tag>`, prints the digest, and creates a GitHub Release. The workflow can also run manually with an existing `vX.Y.Z` tag in the `tag` input.

## License

GNU General Public License, version 3 or later. See [COPYING](COPYING).
