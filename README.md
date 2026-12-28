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

Requests pass through unchanged except for the credential and model name, preserving prompt caching and tool calls. Budget holds are taken transactionally before calls go upstream, so concurrent calls and hang-ups cannot get around a limit. A few features [can overshoot their hold](#call-it). Backends are live-checked before acceptance, and no prompt or response text is logged or stored.

[docs/spec.md](docs/spec.md) says what it is meant to do. It does this much of it now:

- takes calls in the formats of Anthropic Messages, OpenAI Responses, OpenAI Chat Completions, OpenAI Embeddings (`/v1/embeddings`) and Gemini (`/v1beta/models`: `generateContent`, `streamGenerateContent` with or without `alt=sse`, `countTokens`, and model listing)
- sends each to a backend that has the model and speaks the format
- falls back on rate limits, outages, or out-of-credit errors before any answer bytes are sent, trying the same model on other backends first and then configured fallback chains, with cooldowns and sticky conversation affinity
- checks each backend for streamed tool calls, caching, token usage and complete call records before saving it, and again every day
- makes keys with limits in dollars, tokens and calls, for periods from a minute to forever, and on calls at the same time, an expiry date, fallback permissions, and the backends and models they may use
- refuses calls that search the web when the key may not, or that are larger than the key allows
- records what each call used and cost
- serves Prometheus metrics at `/metrics`

## Run it

It needs Postgres and Go 1.27 or newer. At each start it creates or changes its tables as the version needs.

```sh
export IC_DATABASE_URL=postgres://user:password@localhost/inference_control
export IC_ADMIN_TOKEN=$(openssl rand -hex 32)
export IC_CREDENTIAL_OPENROUTER=...
go run .
```

`IC_LISTEN` is the address it listens on, `127.0.0.1:8080` by default.

These variables make it report its panics and unexpected errors to an error tracker that speaks Sentry's protocol,
such as GlitchTip. Without `IC_SENTRY_DSN`, or with a malformed one, it reports nothing.

| Variable | What it is |
|---|---|
| `IC_SENTRY_DSN` | The address of the project, `https://PUBLIC_KEY@HOST/PROJECT_NUMBER`, with `http` or `https` |
| `IC_SENTRY_ENVIRONMENT` | The environment that events name, such as `production` |
| `IC_SENTRY_RELEASE` | The release that events name, by default the version of the program |

An event has the message of the log record, the types of the errors, the stack, the id of the call, and the names of
the backend and the host. It leaves out the text of an error unless the gateway wrote it, because the text can quote a request. The
log has the full text. A failure that repeats is reported once in 10 minutes.

`GET /healthz` requires no credentials and makes no calls to AI backends. It pings Postgres with a
2-second timeout and answers HTTP 200 with `ok` when reachable, or HTTP 503 with `unavailable` when
unreachable.

Run `inference-control -version` to print the embedded version string and exit 0 without setting
`IC_ADMIN_TOKEN` or `IC_DATABASE_URL`. The version defaults to `dev` and is set at build time with
`-ldflags "-X main.version=..."`.

### Upgrade

Each change to the tables is applied once and recorded in the table `schema_versions`. All the changes of one
start are applied together or not at all, and two instances cannot apply them at once. Stop the old program
before you start a newer one: a call that an old program ends after the change can be missing from `/metrics`. A
program refuses to start on a database that a newer version has changed.

Rules cannot block a feature. v0.5.0 could block `web_search`, `images`, `audio` and `pdfs`, and stored rules that
name them do not block them any more, with no warning at the start. Remove the `block` lines from the rules, because
`PUT /api/rules` refuses them. A key whose rules had only a `block` line is restricted by nothing until you give it
other rules.

v0.5.0 moved fallback chains, which `/api/fallbacks` set, into the [rules](#rules). When you upgrade from v0.3.0,
v0.4.0 or v0.4.1 and have chains, the program refuses to start and changes nothing. The same happens to a database
from an untagged `main` that holds restrictions on keys.

1. Read out what the error names, with the `SELECT` that it gives. Keep the result.
2. Run the `DROP` or `ALTER` statement that it gives.
3. Start the program again.
4. Write the chains and restrictions as KDL and send them with `PUT /api/rules`. Give each restricted key its
   rules with `PUT /api/keys/{id}/rules`. Until then, it is not restricted.

v0.5.0 itself deletes the chains at its first start without a warning. If you have run it, only a backup of the
database still has them.

### Container image

The container image runs as user `65534:65534`, sets `IC_LISTEN=0.0.0.0:8080`, exposes port `8080`, and
includes a `HEALTHCHECK` that probes `/healthz` on the configured `IC_LISTEN` port.

```sh
make image
```

This builds `inference-control:dev` for the local host platform. Pass `VERSION=v0.1.0` and `IMAGE=...`
to override the embedded version and image tag.

```sh
docker buildx build --platform linux/amd64,linux/arm64 --build-arg VERSION=dev .
```

This verifies that the multi-architecture build succeeds for both `linux/amd64` and `linux/arm64`.

## Control it

Every `/api` call needs `Authorization: Bearer $IC_ADMIN_TOKEN`.

Add OpenRouter. `credential_env` names the variable that holds its key, which must start with
`IC_CREDENTIAL_`. `check_models` names the model to run the live checks with for each format listed in
`formats`. `estimate` is the price, in dollars per million tokens, of a model that has no price of its
own. `PUT /api/backends/{name}` runs the checks for each format before saving and refuses a backend
that fails, saving nothing. A daily run checks each saved backend again; a failure is logged, shown in
`GET /api/backends`, and the backend stays in use.

```sh
curl -X PUT localhost:8080/api/backends/openrouter -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '{
  "base_url": "https://openrouter.ai/api",
  "credential_env": "IC_CREDENTIAL_OPENROUTER",
  "formats": ["anthropic", "responses", "chat", "embeddings"],
  "check_models": {"anthropic": "claude-haiku-5-5", "responses": "gpt-6-luna", "chat": "gpt-6-luna", "embeddings": "text-embedding-3-small"},
  "estimate": {"input": 10, "cache_read": 10, "cache_write": 10, "output": 50},
  "position": 1
}'
```

This adds the backend after the live checks pass for all four formats. When `embeddings` is in
`formats`, model discovery also fetches `/v1/embeddings/models` if the backend serves it (as
OpenRouter does), and the live check for `embeddings` makes one call to `/v1/embeddings` and checks
that it returns an embedding vector, input token usage, and the answering model.

Add Anthropic. It uses `x-api-key` authentication and lists models across pages without prices, so its
calls are estimated from OpenRouter's listed prices for the same models until you set per-model prices
in `prices` (falling back to `estimate`). `position` decides which backend is asked first when more than
one serves the same model; callers can ask for one first with `anthropic/claude-opus-5-5` or
`openrouter/claude-opus-5-5`. If that one fails, the call can move to another backend. To prevent that, list
only the allowed ones in the key's `backends`.

```sh
curl -X PUT localhost:8080/api/backends/anthropic -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '{
  "base_url": "https://api.anthropic.com",
  "credential_env": "IC_CREDENTIAL_ANTHROPIC",
  "auth": "x-api-key",
  "formats": ["anthropic"],
  "check_models": {"anthropic": "claude-haiku-5-5"},
  "estimate": {"input": 10, "cache_read": 1, "cache_write": 12.5, "cache_write_1h": 20, "output": 50},
  "position": 0
}'
```

Add Google Gemini. It uses `x-goog-api-key` authentication (never in the URL) and lists models across
pages without prices, so its calls follow the same price order as Anthropic: admin-set `prices`, then
another backend's listed price (such as OpenRouter, including `audio_input`, `audio_cache_read`,
`image_input`, `audio_output`, `image_output` and `web_search`), then `estimate`. Because Google's
implicit caching is opportunistic across replicas and leaves roughly the last 2,000 tokens uncached,
the live Gemini check sends a ~20,000-token prompt and retries follow-up calls on the same prefix up to
three times, passing if at least one reads 80% or more from the cache.

```sh
curl -X PUT localhost:8080/api/backends/google -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '{
  "base_url": "https://generativelanguage.googleapis.com",
  "credential_env": "IC_CREDENTIAL_GOOGLE",
  "auth": "x-goog-api-key",
  "formats": ["gemini"],
  "check_models": {"gemini": "gemini-helium"},
  "estimate": {"input": 4, "cache_read": 0.4, "cache_write": 4, "output": 20, "web_search": 0.035},
  "position": 0
}'
```

Make a key. The answer's `secret` is shown once.

```sh
curl localhost:8080/api/keys -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '{
  "name": "interviews",
  "limits": [{"period": "day", "usd": 20}, {"period": "month", "usd": 100, "tokens": 500000000}],
  "models": ["claude-*", "gpt-*"],
  "allow_model_fallback": false,
  "allow_paid_fallback": false,
  "expires_at": "2027-06-30T00:00:00Z"
}'
```

A limit's `period` is `day`, `month` or `total`, in UTC, or `hour` or `minute`. An hour is always the last 60
minutes and a minute the last 60 seconds, so a burst cannot spend the limit twice around a reset. They count
what a call used until that long after the call ended, and `GET /v1/key` gives no reset time for them.

A limit has `usd`, `tokens`, `calls`, or several of them. For requests and tokens per minute, add a limit for a
minute:

```sh
curl -X PUT localhost:8080/api/keys/1/limits -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '[
  {"period": "day", "usd": 20},
  {"period": "minute", "calls": 60, "tokens": 400000}
]'
```

- A key still needs a limit in `usd` or `tokens` for an hour or longer. The others do not bound what it spends.
- `calls` counts the calls that began in the period. When one backend fails and another is tried, each attempt
  counts, because each uses the quota of a backend.
- `tokens` counts a running call as the most it could use. A call that allows an answer of 64,000 tokens
  does not fit a limit of 60,000 tokens in a minute, however short its answer would be.
- A call that is too fast is refused with a 429 and a `Retry-After` header. One that is larger than the whole
  limit is refused with a 402, because it can never fit. So is every other call that is over a limit in `usd`
  or `tokens`.
- `max-in-flight` limits the calls that a key makes at the same time. It is one of the restrictions below.

A key with `models` cannot use a tool that runs a model of its own, such as OpenRouter's `openrouter:advisor` or
`openrouter:fusion`, or `image_generation`, because the tool could run one that the key may not use.

`allow_model_fallback` defaults to `true` (set to `false` to allow only same-model failover across
backends). `allow_paid_fallback` defaults to `false` (free backends never fall back to paid backends
unless this is `true`). When a free backend comes first and its model list cannot be read, such as after a
restart while it is down, a key without `allow_paid_fallback` is refused with a 502 for any model that a paid
backend would have served.

### Rules

Fallback chains, and caps on a key's calls, are written in one [KDL](https://github.com/kdl-org/kdl)
document, such as this `rules.kdl`:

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

This replaces all of the rules with the file. The answer shows how they were read. `--data-binary` keeps the
line breaks, which `-d` removes.

```sh
curl -X PUT localhost:8080/api/rules -H "Authorization: Bearer $IC_ADMIN_TOKEN" --data-binary @rules.kdl
```

`GET /api/rules` returns the document as it was written, with its comments. A mistake is refused with its line,
and the rules stay as they were. A name with a slash needs quotes. `/-` in front of a `fallback`, a `try` or
another line switches it off.

#### Restrictions

A key refers to a set of `rules` by name, from when it is made (`"rules": "interviews"`) or later. The key keeps its
secret. This gives key 1 the set, and `null` in its place lifts it:

```sh
curl -X PUT localhost:8080/api/keys/1/rules -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '"interviews"'
```

A change to a set applies to every key that refers to it. A set that a key refers to cannot be removed.

A call that breaks a restriction is refused with a 403 that names it, or for `max-in-flight`
with a 429. The gateway never removes a tool or lowers a maximum, because the body must not change.

- `max-request-bytes` counts the bytes of the body. The number of tokens is not known before the call.
- `max-output-tokens` is for the whole call. The answers of `n` or `candidateCount`, the extra answer that each of
  Claude's web searches allows, the summary of a compacted conversation, and the answers of `fallbacks` all count. A call that sets no maximum above zero is
  refused, and so is one with a tool that OpenRouter runs. So is one with a part that could make the answer longer
  unseen: a tool that runs at the backend and is not known (such as `web_fetch`, code execution and remote MCP
  servers), an unknown plugin, OpenRouter's presets and `provider.options`, and `fallbacks` to a model that is not
  Claude. Codex sets no maximum,
  so it cannot use a key with this restriction.
- `max-in-flight` counts the calls that are running. When the gateway is killed in the middle of a call, nobody
  records its end. It then takes up room here for 31 minutes after it began, and its tokens count against a limit for
  a minute for an hour.

#### Fallback chains

A `fallback` names what failed: `backend/model`, a model, `backend/*`, or `default`. The most specific one
wins, whatever their order. Each `try` is a model, or `backend/model`, in the order to try them. Other
backends that have the same model are always tried first. Failed backends cool down for 30 seconds (respecting
integer `Retry-After` up to 5 minutes). A backend that sends no response headers for a streamed call within 5
minutes is left for the next one, and that attempt counts the most it could have used. A plain call waits up
to 30 minutes, the limit on every call, because its headers come with the finished answer. Multi-turn
conversations stick to the backend that answered earlier turns for an hour using an in-memory hash of the
conversation prefix. Embedding calls move only to another backend with the same model, because vectors from
different models cannot be compared. When no other backend can be tried, the caller gets the last backend's
error.

### Every control call

| Call | What it does |
|---|---|
| `GET /api/backends`, `PUT` and `DELETE /api/backends/{name}` | Lists, sets and removes backends |
| `GET`, `PUT` and `DELETE /api/rules` | Returns, replaces and removes the rules, in KDL |
| `GET` and `POST /api/keys` | Lists and makes keys |
| `PUT /api/keys/{id}/limits` | Replaces a key's limits |
| `PUT /api/keys/{id}/rules` | Changes which set of rules a key refers to |
| `DELETE /api/keys/{id}` | Revokes a key |
| `GET /api/calls?key_id=&before=&limit=` | Lists the records of calls, newest first |
| `GET /metrics` | Serves Prometheus metrics in text exposition format |

### Metrics

`GET /metrics` requires `Authorization: Bearer $IC_ADMIN_TOKEN`. It returns HTTP 401 when the token is
missing or wrong. It makes no calls to AI backends and responds with
`Content-Type: text/plain; version=0.0.4; charset=utf-8`. The counts of calls, tokens and cost are totals that grow
as calls end, so a scrape does not take longer as the records of calls pile up.

| Metric | Type | Labels | What it reports |
|---|---|---|---|
| `inference_control_calls_total` | counter | `backend`, `format`, `key`, `status` | Settled calls from Postgres (`key=""` for backend check calls) |
| `inference_control_tokens_total` | counter | `backend`, `format`, `key`, `kind` | Settled tokens by `kind` (`input`, `cache_read`, `cache_write`, `cache_write_1h`, `output`) |
| `inference_control_cost_usd_total` | counter | `backend`, `format`, `key`, `estimated` | Settled cost in USD, split by whether the cost is estimated (`true` or `false`) |
| `inference_control_refusals_total` | counter | `key`, `reason` | In-memory count of gateway refusals (`budget`, `rate_limit`, `auth`, `permission`, `invalid_request`, `not_found`, `overloaded`, `backend_error`) |
| `inference_control_backend_check_ok` | gauge | `backend` | `1` when the latest backend check succeeded, `0` when it failed |
| `inference_control_backend_check_timestamp_seconds` | gauge | `backend` | Unix timestamp in seconds of the latest backend check |

## Call it

Claude Code: set `ANTHROPIC_BASE_URL=http://localhost:8080` and `ANTHROPIC_API_KEY` to a key. Codex: use
`http://localhost:8080/v1` as the `base_url` of a model provider with `wire_api = "responses"`. OpenAI
embeddings callers (such as OpenAI SDKs sending `POST /v1/embeddings`): set
`OPENAI_BASE_URL=http://localhost:8080/v1` and `OPENAI_API_KEY` to a key. `agy`
(Antigravity CLI): set
`{"modelProvider":"gemini","customModelsConfig":{"customModels":{"helium":{"modelName":"gemini-api://gemini-helium","label":"Gemini Helium"}}}}`
in `~/.gemini/antigravity-cli/settings.json`, `GOOGLE_GEMINI_BASE_URL=http://localhost:8080`, and
`GEMINI_API_KEY` to a key, then run `agy --model helium`.

A body is refused with a 400 when it has more than 500,000 commas, arrays and objects, has arrays and objects more than 64 deep (the outer
object included), or holds tens of megabytes of text more than 10 deep. So is one that takes more than 5 minutes to
arrive. The bodies of all running calls can have 256 MiB together, and those of one key 64 MiB. A call that does not fit is
refused with a `Retry-After` header, and a 429 when its key has no room or a 503 when the gateway has none.

A model can be named as its maker does, `claude-opus-5-5`, or with its backend,
`anthropic/claude-opus-5-5` or `openrouter/claude-opus-5-5`. `GET /v1/models` lists the ones the key may
use; `GET /v1beta/models` lists Gemini-format models in Google's shape. Caller keys are accepted in
`Authorization: Bearer`, `x-api-key`, or `x-goog-api-key`; `/v1beta` also accepts the `key` query
parameter (neither is forwarded upstream or logged).

Of a caller's headers, only the ones in `forwardedHeaders` in `server.go` reach the backend, such as `anthropic-beta`,
the name of the program and the id of the session. `OpenAI-Project` and `OpenAI-Organization` do not, because they
could choose which project of your account pays. A query on `/v1` other than `beta` is refused with a 400.
Of a backend's headers, only the ones in `returnedHeaders` reach the caller, such as `Retry-After` and the id of the
request. The ones that name your organization or state your account's rate limits do not.

Callers can inspect their own key and calls with the same key:

| Call | What it does |
|---|---|
| `GET /v1/key` | Returns the key's id, name, limits with spent/remaining dollars, tokens and calls and reset times, and minimum `remaining_usd` (counting in-flight holds as spent) |
| `GET /v1/calls?limit=&before=` | Lists the key's call records, newest first, in the same shape as `GET /api/calls` |
| `GET /v1/calls/{id}` | Returns one settled call record belonging to the key, or 404 until the call has settled |

Every answer to a model call carries `X-Inference-Control-Call: <id>`, set before the body starts.
When the key has a dollar limit, the answer also carries `X-Inference-Control-Remaining-USD: <amount>`
with the key's minimum remaining dollars across its limits, counting in-flight holds (including the
call's own hold).

A call is refused when it has a top-level field that the gateway does not know, because the field could add to the
cost. This holds for every key and backend, so a new field of a maker works only after it is added to
`knownFields` in `body.go`. A field that is `null` is let through.

A call is refused when it could cost more than the key has left. Embedding calls (`/v1/embeddings`)
have no output tokens and hold only for the input body and any linked images, settling from reported
`usage.cost`, the model's listed input price, or the backend estimate. For generation formats, that hold covers the request body
at one token for each byte of text, each image at 5,000 tokens for a Claude or Gemini model and 50,000 for any
other, the longest answer it allows (when a call sets no maximum, the model's listed output limit on a maker's
own list—`outputTokenLimit` on Gemini, `max_tokens` on Anthropic—or at least 128,000 tokens otherwise, raised by
`top_provider.max_completion_tokens` on OpenRouter when higher; a model on a backend without a listed limit that
writes more than 128,000 tokens, or a call that OpenRouter routes to a provider with a longer limit than the
listed one, can overshoot the hold until it settles), the one-hour cache write price, any prompt-size price tier
the request could reach, `candidateCount`, audio/image rates,
service tiers (`flex` at the full price, in case the answer does not say that it applied), and billed server tool fees. A call with `fallbacks` holds for every model it lists, at the highest of their prices, because each one that starts to answer is billed. A call that lets Claude compact the conversation holds for the summary too: another answer, and reading the conversation twice. On Anthropic (where the backend does not report costs),
`web_fetch` and `code_execution` are refused because their token or container costs cannot be bounded;
`web_search` requires `max_uses` and holds the per-search fee, one whole answer, and up to 4,000 output tokens for each
search. A call that writes more than that around its searches can overshoot the hold until it settles, and
one whose use the backend never reports counts as what was held. The
input tokens of search results cannot be bounded ahead of time and can overshoot the hold until the call
settles. On Responses, a web search tool holds the per-search fee for the number of searches in
`max_tool_calls`, or for 30 when the call does not set it. Chat Completions has no such field, so it always holds
for 30 there. Codex does not set it, so each of its
calls with web search on holds $0.30 for searches at $0.01 each until it settles. OpenRouter's own search
tool holds for its `max_uses`, but for no more than 30, and its `web` plugin and `web_search_options` for one search. A `service_tier` of
`priority` or `fast` holds for twice the price, and counts twice an estimated price even if the backend served the
call at a lower tier. A tier whose price is not known, such as `ultrafast`, is refused. A
tier that is set in the backend account's own settings is not seen, so leave it at the default there. An uncapped
call that searches more than 30 times, the text that searches add to the input, and a search that costs more than the
model's listed price can overshoot the hold until the call settles. On backends that report costs (such as OpenRouter),
server-side tools with costs of their own besides web search—`image_generation`, `code_interpreter`, Anthropic's advisor
(`advisor_20260301`), OpenRouter's `openrouter:advisor`, `openrouter:fusion`, `openrouter:subagent`, and
`openrouter:image_generation`, and hosted shell or code tools—hold only for the outer call and can overshoot the hold
until the call settles; the next call is refused once the key is over its limit, so a key can pass its limit by one
round of in-flight calls. Outside Gemini, inline PDFs (and compressed files in Responses such as `.docx`, `.pptx` and
`.xlsx`) hold only for their bytes in the body, so multi-page PDFs, compressed text, and OpenRouter's `mistral-ocr`
per-page fee can overshoot the hold until the call settles. On Gemini, `cachedContent`, `fileData`, inline video, and
unbounded server tools (`codeExecution`,
`urlContext`, `googleMaps`, `fileSearch`, `computerUse`, `mcpServers`) are refused; `googleSearch` is
allowed and holds for 5 search queries per call before settling for the number reported in the answer, so
a call that executes more than 5 search queries can overshoot the hold until it settles. Inline PDFs are
held as one image plus byte size rather than Google's 1,000-page maximum, so a multi-page
PDF can overshoot the hold until it settles. `countTokens` is free and holds nothing, but it needs a valid key
and an allowed model, counts as a call for limits on `calls` and for `max-in-flight`, and is recorded with no tokens and
no cost. A call that OpenRouter makes with your own key at a provider counts OpenRouter's fee and the provider's charge, or an
estimate when OpenRouter does not report the charge. Calls whose cost is estimated (including all Anthropic and Gemini calls) are marked with
`cost_estimated: true` and their `cost_source` in `GET /api/calls`.

## Test it against real backends

`make test` uses fake backends, which cannot show how a real one reads a request or reports its use. The live suite
sends about six small calls for each format of each backend that a running gateway has, to the models in `check_models`.
It checks that each call cost no more than was held for it, that the gateway could read its use, also when the caller
hung up, and that the backend kept to the limit on the answer that the gateway read. Embeddings are left out.

It spends money. Without `-spend` it lists the calls and makes none:

```sh
IC_ADMIN_TOKEN=... go run ./live
IC_ADMIN_TOKEN=... go run ./live -spend 1.00
```

`-spend` is the most dollars to spend. It becomes the limit of a key that the suite makes for each backend, revokes at the
end, and that expires after an hour. The gateway under test enforces it, so set a limit at each backend too. A call that
sets no maximum holds the longest answer of its model, and is reported as not checked when `-spend` does not cover
that. `-url` names another gateway than `http://127.0.0.1:8080`, and `-backend` runs one backend alone.

This makes one call with Codex, whose handling of the answers the suite does not check:

```sh
IC_KEY=... codex exec -m gpt-6-luna -c model_provider=ic \
  -c 'model_providers.ic={name="ic",base_url="http://127.0.0.1:8080/v1",env_key="IC_KEY",wire_api="responses"}' 'Say hi.'
```

## Release

Push a semantic version tag matching `vX.Y.Z` to trigger `.github/workflows/release.yml`.

```sh
git tag -s v0.1.0 -m v0.1.0
git push origin v0.1.0
```

This creates a signed tag and starts the release workflow on GitHub Actions. You can also run the
workflow manually from the GitHub Actions tab by supplying an existing `vX.Y.Z` tag in the `tag` input.

The release workflow checks out the tag, runs `make test` against Postgres 17, builds and pushes a
multi-architecture (`linux/amd64` and `linux/arm64`) image to `ghcr.io/zetlen/inference-control:<tag>`,
prints the image reference and manifest digest to stdout and the job summary, and creates the GitHub
Release if one does not already exist for that tag.

## License

GNU General Public License, version 3 or later. See [COPYING](COPYING).
