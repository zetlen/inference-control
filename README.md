# inference-control

One address for every AI model you use, hosted or local, with a key and limits for each caller. Requests
pass through unchanged except for the model's name and the credential, so prompt caching and tool calls
work as they do without it.

[docs/spec.md](docs/spec.md) says what it is meant to do. It does this much of it now:

- takes calls in the formats of Anthropic Messages, OpenAI Responses and OpenAI Chat Completions
- sends each to a backend that has the model and speaks the format
- checks each backend for streamed tool calls, caching, token usage and complete call records before saving it, and again every day
- makes keys with limits in dollars and tokens, an expiry date, and the backends and models they may use
- records what each call used and cost

Fallback chains, Gemini's format and `/metrics` are not built.

## Run it

It needs Postgres and Go 1.27 or newer. It creates its tables at the first start.

```sh
export IC_DATABASE_URL=postgres://user:password@localhost/inference_control
export IC_ADMIN_TOKEN=$(openssl rand -hex 32)
export IC_CREDENTIAL_OPENROUTER=...
go run .
```

`IC_LISTEN` is the address it listens on, `127.0.0.1:8080` by default.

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
  "formats": ["anthropic", "responses", "chat"],
  "check_models": {"anthropic": "claude-haiku-5-5", "responses": "gpt-6-luna", "chat": "gpt-6-luna"},
  "estimate": {"input": 10, "cache_read": 10, "cache_write": 10, "output": 50},
  "position": 1
}'
```

This adds the backend after the live checks pass for all three formats.

Add Anthropic. It uses `x-api-key` authentication and lists models across pages without prices, so its
calls are estimated from OpenRouter's listed prices for the same models until you set per-model prices
in `prices` (falling back to `estimate`). `position` decides which backend is asked first when more than
one serves the same model; callers can still pick one explicitly with `anthropic/claude-opus-5-5` or
`openrouter/claude-opus-5-5`.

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

Make a key. The answer's `secret` is shown once.

```sh
curl localhost:8080/api/keys -H "Authorization: Bearer $IC_ADMIN_TOKEN" -d '{
  "name": "interviews",
  "limits": [{"period": "day", "usd": 20}, {"period": "month", "usd": 100, "tokens": 500000000}],
  "models": ["claude-*", "gpt-*"],
  "expires_at": "2027-06-30T00:00:00Z"
}'
```

| Call | What it does |
|---|---|
| `GET /api/backends`, `PUT` and `DELETE /api/backends/{name}` | Lists, sets and removes backends |
| `GET` and `POST /api/keys` | Lists and makes keys |
| `PUT /api/keys/{id}/limits` | Replaces a key's limits |
| `DELETE /api/keys/{id}` | Revokes a key |
| `GET /api/calls?key_id=&before=&limit=` | Lists the records of calls, newest first |

## Call it

Claude Code: set `ANTHROPIC_BASE_URL=http://localhost:8080` and `ANTHROPIC_API_KEY` to a key. Codex: use
`http://localhost:8080/v1` as the `base_url` of a model provider with `wire_api = "responses"`.

A model can be named as its maker does, `claude-opus-5-5`, or with its backend,
`anthropic/claude-opus-5-5` or `openrouter/claude-opus-5-5`. `GET /v1/models` lists the ones the key may
use.

A call is refused when it could cost more than the key has left. That hold covers the request body,
the longest answer it allows, the one-hour cache write price, any prompt-size price tier, and billed
server tool fees. On Anthropic (where the backend does not report costs), `web_fetch` and
`code_execution` are refused because their token or container costs cannot be bounded; `web_search`
requires `max_uses` and holds the per-search fee plus `1 + max_uses` output turns, though search result
input tokens cannot be bounded ahead of time and can overshoot the hold until the call settles. Calls
whose cost is estimated (including all Anthropic calls) are marked with `cost_estimated: true` and their
`cost_source` in `GET /api/calls`.

## License

GNU General Public License, version 3 or later. See [COPYING](COPYING).
