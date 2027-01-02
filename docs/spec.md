# inference-control: spec

This is what the program is meant to do. The README says what is built.

## Purpose

One address for every AI model its owner uses, hosted or local, with a key and limits for each caller.

## The rules

1. **Backends may have untrustworthy prices.** The gateway accepts such a backend and marks its costs
   as estimates.
2. **Callers may not get around their limits.** Every call is counted against its key, whatever happens
   to the call and however little is known about its price.
3. **The gateway never degrades a call itself.** It refuses a configuration that would break
   auditability, caching or proper inference, and says which check failed.

## What it does

1. **Backends.** A backend is an address, a key, the request formats it speaks, and how its calls are
   priced. The formats are Anthropic Messages, OpenAI Responses, OpenAI Chat Completions, OpenAI
   Embeddings and Gemini. Non-LLM endpoints and format translation are out of scope.
2. **Models.** It asks each backend which models it has, gives each model one name, and says which
   backends and formats serve it. There is no hand-kept model list.
3. **Keys.** A key has spending limits, rate and concurrency limits (requests per minute, tokens per
   minute, and maximum in-flight calls), an expiry date, restrictions (caps on
   request and output sizes, without inspecting prompt prose), and the backends and models it may use. A spending limit is in dollars, in
   tokens, or both, for each period it names, such as a day and a month. An hour is the last
   60 minutes, not a clock hour, so a burst cannot spend the limit twice around a reset.
4. **Routing and fallback.** A chain of models to try when a backend cannot answer. The chains, and the
   named sets of restrictions that keys refer to, are written in one KDL document.

Control is through a JSON HTTP API, with the KDL document sent as a raw body to an endpoint of its own. The
gateway keeps it as it was written, so that its comments come back. If it ever has a web page, the page is static files that
call the same API, and the server renders nothing.

## The first four backends

| Backend | Formats it would serve | Cost of a call |
|---|---|---|
| OpenRouter | Anthropic, Responses, Chat, Embeddings | Reported by OpenRouter |
| Anthropic | Anthropic | Estimated from tokens |
| Gemini | Gemini | Estimated from tokens |
| Local | What the server speaks | Set by an administrator, zero allowed |

OpenRouter publishes a price for each model it lists. The gateway uses that price as the estimate for
the same model on Anthropic or Gemini, until an administrator sets another.

Anthropic and Gemini need an API account each, billed by use. A personal subscription is not used as a
backend.

Claude can fall back between Anthropic and OpenRouter. A caller that speaks Gemini's format has only
the Gemini backend. GPT models come only from OpenRouter.

Gemini caches repeated prompts by itself. Its separately created caches are not supported in the first
version, and a request that names one is refused.

## Model names

The names follow omp: `backend/model`, such as `openrouter/claude-opus-5-5`, or `claude-opus-5-5`
alone for any backend that has it.

Backends spell the same model differently: `claude-opus-5-5` and `anthropic/claude-opus-5.5`. The
gateway matches them by a rule: drop the maker's prefix, and treat a dot and a hyphen as the same. It
then sends the name the backend itself listed. A new model needs no entry anywhere. Two models on one
backend that the rule cannot tell apart are refused, and an administrator names them.

## Fallback

The chains follow omp: a list keyed by model, by `backend/*`, or by `default`, where the most specific
key wins and the model that failed is skipped.

- It moves on only for a rate limit, an outage, or a backend that is out of credit. It does not move on
  for a request the backend refused as wrong.
- A streamed call whose backend sends no response headers for 5 minutes counts as an outage, and the
  call counts the most it could have used. A plain answer can take longer than that to begin, so only
  the 30-minute limit on a whole call ends one.
- It moves on only before any of the answer has been sent.
- It tries only backends that speak the caller's format.
- **It never moves from a free or prepaid backend to one that charges per token**, unless the key
  allows it. Every step counts against the same key's limits. A free backend that comes first and whose
  models cannot be read counts as the start.
- An embedding call never moves to a different model, because vectors from different models cannot be
  compared.
- It tries the same model on another backend before a different model. A key can forbid a different
  model. An interview tool would, when the candidate chose the model.
- A conversation stays on the backend that answered it, because moving loses its cache.
- The answer's headers and the record name the model and backend that answered.

## What it changes in a request

It replaces the credential, and passes on only the headers and query parameters that it knows, because others could
choose who pays or leave the usage out of the answer. It may replace the model name with the backend's name for the same model.
It changes nothing else in the body.

Of the headers of an answer, it passes on only the ones that it knows, because others could tell a caller about the
owner's account.

## Checks on a backend

The gateway runs these against the live backend, once for each format, before the backend can be used.
The administrator names the model to check each format with, because the checks cost a few cents on a
paid backend.

| Protects | Check | Refused when |
|---|---|---|
| Proper inference | A streamed conversation with a tool call and its result | The stream breaks, or the tool call or its result is lost |
| Caching | The same conversation, one turn longer | A cached token costs less than another input token, and the second call does not read most of the first from the cache (Gemini sends ~20,000 tokens and retries up to three follow-up calls on the same prefix because its implicit cache is opportunistic and leaves roughly the last 2,000 tokens uncached) |
| Limits on callers | The reported usage | The backend reports no token usage, because then no limit can hold |
| Auditability | The record of both calls | A field below is missing |

For `embeddings`, the live check sends one embedding request and refuses the backend if it returns no
embedding vector, reports no input token usage, or omits the answering model.

When several backends serve one model, an administrator puts the backends in order. The gateway never
picks at random.

The checks run again every day. A backend that starts to fail is reported and stays in use, so a check
cannot end a live interview. A person decides whether to turn it off.

## Cost

The cost of a call comes from the first of these that exists:

1. the cost the backend reports, with what the provider charged when OpenRouter used the owner's own key there. When
   OpenRouter does not say what that was, the next source counts
2. the price set for that model on that backend
3. the price listed by that backend for the model
4. the price listed by another backend (such as OpenRouter) for the same model
5. a price estimated for the backend as a whole, which an administrator can set

The record says whether the cost is an estimate and which source was used. Every source after the first
is an estimate. A new model works on the day it is released, whether or not it has a price, and a model
with no known price is never treated as free.

An administrator can set a price of zero, such as for a local server. A key that may use one
must have a token limit, because a dollar limit would never be reached.

## Callers

The gateway holds each key to its limits:

- **Before a call**, it holds back the most the call can use: a token for each byte of text, the largest
  size of each image, and the longest answer it allows. The README lists the few features whose cost can pass
  what is held, such as web search. Calls that run at the same time
  cannot pass a limit together.
- **When a caller hangs up**, the call still counts. The gateway reads the backend's answer to the end,
  or counts the estimate.
- **When a backend times out or breaks** (status 408, 500 or 504) and does not say what the call used, the
  call counts the most it could have used, because the backend may have done the work. Other errors
  without reported use count nothing. A call with Claude's web search counts what was held for it, which is less
  than the most it could have used: one failed search would otherwise use up the whole limit of most keys.
- **When a backend reports use that cannot be true**, such as a count or a cost below zero, the call counts the
  most it could have used. A number above any real call counts as 10^15 tokens or 1,000,000 dollars.
- **When a limit is reached**, the next call is refused with a message that names the limit and the time
  it resets, or for an hour, the time room starts to come back.
- **An expired or revoked key** is refused from that moment.
- **An administrator can reset a key's limits**, such as after a runaway program used them up. The calls
  made before the reset stop counting against the key, and their records stay.
- **A field that the gateway does not know** at the top of a request is refused in every format, because it could
  make the call cost more than is held for it.
- **What reading a call costs** is bounded. A body is refused before it is parsed when it is larger than 64 MiB
  or the key's `max-request-bytes`, has more than 500,000 commas, arrays and objects, has arrays and objects more than 64 deep, or
  has so much text so deep that reading it at every level would take long. No more of it is read into memory than
  those sizes allow, and it has 5 minutes to arrive. The bodies of all running calls can have 256 MiB together, and a
  call that does not fit is refused until another ends. One key can have a quarter of that, because a body is read
  before the other limits of its key are checked, and otherwise one key could shut out the rest at no cost.
- **What reading an answer costs** is bounded too. The gateway keeps at most 64 MiB of an answer that it has not
  read the usage of: a line of a stream, or a whole answer that is not streamed. A longer one still reaches the
  caller, and the call counts the most it could have used.
- **Rate and concurrency limits** cap requests per minute (RPM), tokens per minute (TPM), and
  simultaneous in-flight calls per key, so one runaway caller cannot exhaust a shared backend's quota.
  Each attempt at a backend counts as a request, and a running call counts as the most tokens it could use.
  They do not replace a spending limit, which every key has.
- **Restrictions** cap the bytes of a request and the tokens of an answer, without inspecting or mutating
  prompt prose. A call whose longest answer cannot be known, such as one with an unknown tool that runs at
  the backend, is refused to a key with a cap on the answer. The gateway blocks no feature and no kind of
  content: a policy on those is not a limit on spending. These rules are a named set that keys refer to. A set in use cannot be removed, because its
  keys would then be restricted by nothing.
- **A key can be narrowed** to certain backends or models. A key with no such setting can use
  everything.

The gateway reports wasteful callers and does not block them. It passes requests through unchanged, so
a long conversation that is not read from the cache is the caller's doing. The record names the key
and the program that sent it.

## The record of a call

Key, time, format, model asked for, model that answered, backend, status, uncached, cached (including
the one-hour write share) and output tokens, web searches, speed, inference geography, cost, whether
the cost is an estimate, the source of the cost, and the program that made the call. It holds no prompt
or answer text. A check call has no key.

## Reporting

`/metrics` serves counts, tokens, costs, refusals, cache reads and the results of the backend checks in
Prometheus format. The API serves the records of calls (`/api/calls`, `/v1/calls`) and live caller
budget inspection (`/v1/key`, counting in-flight holds). Model responses carry
`X-Inference-Control-Call` and `X-Inference-Control-Remaining-USD` headers so callers can see limits
approaching without waiting for a scrape. Observability is pull-based, except that the gateway can send
its own panics and unexpected errors to an error tracker; alarms and push notifications
belong to a monitoring system or the calling application.

A report of an error holds no text of a request or an answer, no key, credential, header or address, and
no text of an error that could quote one. Refusals and warnings are not reported. Reporting never delays or changes a call.

## What it does not do

It has no format conversion, non-LLM endpoints, prompt-text filtering or guardrails, MCP, plugins,
agent sandboxes, answer or semantic caching, RBAC or ABAC, prompt storage, outbound alerting or
webhooks, or web UI. A feature is added only when one of our own programs needs it.

## First version

- Go and Postgres.
- The four backends above, added in this order: OpenRouter, Anthropic, local, Gemini.

It is accepted when a caller cannot pass a limit by hanging up or by sending calls at the same time, and
when Claude Code and Codex, run through it, show the same cached tokens and cost as they do when they
call the backend directly.
