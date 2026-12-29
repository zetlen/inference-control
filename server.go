package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	formatAnthropic  = "anthropic"
	formatResponses  = "responses"
	formatChat       = "chat"
	formatEmbeddings = "embeddings"
	formatGemini     = "gemini"
)

// callPaths are the paths a call can have, which are the same on this server and on a backend.
var callPaths = map[string]string{
	"/v1/messages":         formatAnthropic,
	"/v1/responses":        formatResponses,
	"/v1/chat/completions": formatChat,
	"/v1/embeddings":       formatEmbeddings,
}

var formatPaths = map[string]string{
	formatAnthropic:  "/v1/messages",
	formatResponses:  "/v1/responses",
	formatChat:       "/v1/chat/completions",
	formatEmbeddings: "/v1/embeddings",
}

const (
	maxBody = 64 << 20
	// maxBodies is the most bytes that the bodies of all running calls may have together. A body stays in memory
	// until its call ends, so without this the callers could use up the memory of the server.
	maxBodies = keysThatFillBodies * maxBody
	// keysThatFillBodies is how many keys it takes to use all of maxBodies. Each can have an equal part of it, so that
	// one key cannot shut out the others. A body is read before the other limits of its key are checked.
	keysThatFillBodies = 4
	// maxCall ends a call whose backend never finishes, and then the call counts the most it could use.
	maxCall = 30 * time.Minute
	// maxHeaderWait is how long a backend may take to send the headers of a streamed answer before the call
	// is abandoned. It is minutes long because a local server may read the whole prompt before it sends them.
	// A plain answer sends its headers when it is complete, so only maxCall bounds it.
	maxHeaderWait = 5 * time.Minute
	// maxBodyWait is how long a caller may take to send the body, which is kept in memory until the call ends.
	maxBodyWait = 5 * time.Minute
	// maxWrite is how long a caller may take to accept a piece of the answer.
	maxWrite = time.Minute
	// healthTimeout bounds how long GET /healthz waits for Postgres to answer a ping.
	healthTimeout = 2 * time.Second
	// healthCheckFailed is logged each time that GET /healthz cannot reach Postgres.
	healthCheckFailed = "health check failed"
)

type server struct {
	store          *store
	adminToken     string
	env            func(string) string
	now            func() time.Time
	client         *http.Client
	headerWait     time.Duration // maxHeaderWait, which tests shorten
	bodyWait       time.Duration // maxBodyWait, which tests shorten
	cacheRetryWait time.Duration // geminiCacheRetryWait, which tests shorten
	maxBodies      int64         // maxBodies, which tests lower
	log            *slog.Logger

	running   sync.WaitGroup // the calls whose use is not recorded yet
	mu        sync.Mutex
	bodies    int64           // the bytes of all the bodies in memory
	keyBodies map[int64]int64 // the same for each key that has any
	lists     map[string]modelList
	refusals  map[refusalKey]int64
	cooldowns map[string]time.Time
	affinity  map[[32]byte]affinityEntry
}

func newServer(st *store, adminToken string, env func(string) string, now func() time.Time, log *slog.Logger) *server {
	return &server{store: st, adminToken: adminToken, env: env, now: now, log: log, headerWait: maxHeaderWait, bodyWait: maxBodyWait, cacheRetryWait: geminiCacheRetryWait, maxBodies: maxBodies, keyBodies: map[int64]int64{}, lists: map[string]modelList{}, refusals: map[refusalKey]int64{},
		cooldowns: map[string]time.Time{}, affinity: map[[32]byte]affinityEntry{},
		// A redirect could carry the backend's credential to another host.
		client: &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
}

func (s *server) handler() http.Handler {
	mux := http.NewServeMux()
	for p, format := range callPaths {
		mux.HandleFunc("POST "+p, func(w http.ResponseWriter, r *http.Request) { s.serveCall(w, r, format) })
	}
	mux.HandleFunc("GET /v1/models", s.serveModels)
	mux.HandleFunc("GET /v1/key", s.serveKey)
	mux.HandleFunc("GET /v1/calls", s.serveCalls)
	mux.HandleFunc("GET /v1/calls/{id}", s.serveCallByID)
	mux.HandleFunc("GET /healthz", s.serveHealth)
	mux.HandleFunc("GET /metrics", s.serveMetrics)
	s.adminRoutes(mux)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Handle /v1beta before ServeMux so dot-segments and percent-encoded slashes are refused rather
		// than normalized into a redirect or rewritten into another endpoint.
		if strings.HasPrefix(r.URL.Path, "/v1beta") || strings.Contains(r.RequestURI, "/v1beta") {
			s.serveGemini(w, r)
			return
		}
		mux.ServeHTTP(w, r)
	})
}

// serveHealth reports whether the server can reach Postgres.
func (s *server) serveHealth(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), healthTimeout)
	defer cancel()
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	if err := s.store.db.Ping(ctx); err != nil {
		s.log.Error(healthCheckFailed, "error", err)
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "unavailable\n")
		return
	}
	io.WriteString(w, "ok\n")
}

// writeRefusal answers in a shape both makers' clients read: Anthropic's reads type and error, OpenAI's reads error.message.
func (s *server) writeRefusal(w http.ResponseWriter, err error) refusal {
	r := refusal{500, "api_error", "The gateway failed. Its log says why."}
	if !errors.As(err, &r) {
		s.log.Error("request failed", "error", err)
	}
	setRetryAfter(w, err)
	writeJSON(w, r.status, map[string]any{"type": "error", "error": map[string]string{"type": r.kind, "message": r.msg}})
	return r
}

// refuse writes the error response and records a caller refusal metric.
func (s *server) refuse(w http.ResponseWriter, keyName string, err error) {
	r := s.writeRefusal(w, err)
	s.recordRefusal(keyName, r.kind)
}

// refuseGemini answers in Google's error shape (error.code, error.message, error.status) and records a caller refusal metric.
func (s *server) refuseGemini(w http.ResponseWriter, keyName string, err error) {
	r := refusal{500, "api_error", "The gateway failed. Its log says why."}
	if !errors.As(err, &r) {
		s.log.Error("request failed", "error", err)
	}
	s.recordRefusal(keyName, r.kind)
	setRetryAfter(w, err)
	writeJSON(w, r.status, map[string]any{
		"error": map[string]any{
			"code":    r.status,
			"message": r.msg,
			"status":  geminiErrorStatus(r.status),
		},
	})
}

// setRetryAfter tells a caller that is too fast when to try again. The header has whole seconds, and it
// names the one after the time, because a call still counts at the very end of its period.
func setRetryAfter(w http.ResponseWriter, err error) {
	var t tooFast
	if errors.As(err, &t) {
		w.Header().Set("Retry-After", strconv.FormatInt(int64(t.after/time.Second)+1, 10))
	}
}

func geminiErrorStatus(code int) string {
	switch code {
	case 400, 415:
		return "INVALID_ARGUMENT"
	case 401:
		return "UNAUTHENTICATED"
	case 402, 429:
		return "RESOURCE_EXHAUSTED"
	case 403:
		return "PERMISSION_DENIED"
	case 404:
		return "NOT_FOUND"
	case 405:
		return "METHOD_NOT_ALLOWED"
	case 502, 503:
		return "UNAVAILABLE"
	case 504:
		return "DEADLINE_EXCEEDED"
	default:
		return "INTERNAL"
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// caller returns the key a request carries.
func (s *server) caller(r *http.Request) (key, error) {
	return s.callerFrom(r, false)
}

func (s *server) callerFrom(r *http.Request, allowGoogle bool) (key, error) {
	secret := ""
	if allowGoogle {
		if qk := r.URL.Query()["key"]; len(qk) > 1 {
			return key{}, refusal{400, "invalid_request_error", "Send only one key query parameter."}
		} else if len(qk) == 1 {
			secret = qk[0]
		}
	}
	if h := r.Header.Get("X-Goog-Api-Key"); h != "" {
		secret = h
	}
	if h := r.Header.Get("X-Api-Key"); h != "" {
		secret = h
	}
	if b, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer "); ok {
		secret = b
	}
	if secret == "" {
		if allowGoogle {
			return key{}, refusal{401, "authentication_error", "Send a key in x-goog-api-key or the key query parameter."}
		}
		return key{}, refusal{401, "authentication_error", "Send a key as \"Authorization: Bearer KEY\", \"x-api-key: KEY\" or \"x-goog-api-key: KEY\"."}
	}
	k, err := s.store.keyBySecret(r.Context(), secret)
	if notFound(err) {
		return key{}, refusal{401, "authentication_error", "This key is not known."}
	}
	if err != nil {
		return key{}, err
	}
	return k, k.usable(s.now())
}

const (
	credentialPrefix = "IC_CREDENTIAL_"
	anthropicVersion = "2026-10-21"
)

// authorize sets the backend's credential.
func (s *server) authorize(h http.Header, b backend) error {
	if b.Auth == "none" {
		return nil
	}
	// Only variables meant for backends are sent to one, so that control of the backends is not a way to
	// read the administrator's token, the database's password or anything else in the environment.
	if !strings.HasPrefix(b.CredentialEnv, credentialPrefix) {
		return ownError("credential_env must start with " + credentialPrefix)
	}
	secret := s.env(b.CredentialEnv)
	if secret == "" {
		return ownError("the variable " + b.CredentialEnv + " is not set")
	}
	switch b.Auth {
	case "x-api-key":
		h.Set("X-Api-Key", secret)
	case "x-goog-api-key":
		h.Set("X-Goog-Api-Key", secret)
	default:
		h.Set("Authorization", "Bearer "+secret)
	}
	return nil
}

// forwardedHeaders are the only headers of a caller that reach a backend on /v1. Others could choose which
// project of the owner's account pays (OpenAI-Project), or leave out of the answer what its cost is counted
// from (X-Codex-Exclude).
var forwardedHeaders = []string{"Content-Type", "Accept", "User-Agent", "Anthropic-Version", "Anthropic-Beta", "X-Codex-Beta-Features",
	"Session-Id", "X-Session-Id", // these can keep a conversation where its prompt cache is
	"Http-Referer", "X-Title", "X-Openrouter-Title"} // OpenRouter's names for the calling program

// geminiForwardedHeaders are the same for Gemini. X-Goog-FieldMask, for one, could leave usageMetadata out of
// the answer.
var geminiForwardedHeaders = []string{"Content-Type", "Accept", "User-Agent", "X-Goog-Api-Client"}

// returnedHeaders are the only headers of a backend that reach a caller. Others could tell a caller about the owner's
// account, such as its organization and its rate limits, or describe the backend's host as if it were this one
// (Strict-Transport-Security, Alt-Svc).
var returnedHeaders = []string{"Content-Type", "Content-Length", "Content-Encoding", "Cache-Control", "X-Accel-Buffering",
	"Retry-After", "Retry-After-Ms", "X-Should-Retry",
	"Request-Id", "X-Request-Id", "X-Generation-Id",
	"Openai-Model", "X-Reasoning-Included"} // Codex reads which model answered and how to count the context

func copyHeaders(dst, src http.Header, names []string) {
	for _, h := range names {
		if vs := src.Values(h); len(vs) > 0 {
			dst[h] = slices.Clone(vs)
		}
	}
}

// allowQuery refuses a query that has more than beta, which Claude Code sends.
func allowQuery(query string) error {
	params, err := url.ParseQuery(query)
	if err != nil {
		return refusal{400, "invalid_request_error", "The query of the address cannot be read."}
	}
	for name := range params {
		if name != "beta" {
			return refusal{400, "invalid_request_error", fmt.Sprintf("Query parameter %.40q is not supported.", name)}
		}
	}
	return nil
}

// addBody counts n more bytes of bodies for the key, or fewer when n is negative, and refuses what does not fit.
func (s *server) addBody(key, n int64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.bodies += n
	s.keyBodies[key] += n
	if s.keyBodies[key] == 0 {
		delete(s.keyBodies, key)
	}
	if most := s.maxBodies / keysThatFillBodies; s.keyBodies[key] > most {
		return slowDown(retryInFlight, "The running calls of this key have more than %d bytes together. Try again when one has ended.", most)
	}
	if s.bodies > s.maxBodies {
		return tooFast{refusal{http.StatusServiceUnavailable, "overloaded_error", "The gateway has too many large requests in memory. Try again when one has ended."}, retryInFlight}
	}
	return nil
}

// countedBody adds what is read to the bytes of bodies in memory. It counts what has arrived and not what the
// caller announced, so that a caller cannot take up room without sending anything.
type countedBody struct {
	io.Reader
	s    *server
	key  int64
	read int64
}

func (b *countedBody) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p)
	b.read += int64(n)
	if full := b.s.addBody(b.key, int64(n)); full != nil {
		return n, full
	}
	return n, err
}

// readBody reads the body of a call, and no more of it than the key may send. The caller of readBody calls done
// when the body is no longer needed, also after an error.
func (s *server) readBody(w http.ResponseWriter, r *http.Request, k key) (body []byte, done func(), err error) {
	limit := int64(maxBody)
	tooLarge := bad("The body has more than %d bytes.", limit)
	if most := k.Restrictions.MaxRequestBytes; most != nil && *most < limit {
		limit = *most
		tooLarge = forbidden("This request has more bytes than this key's max-request-bytes of %d.", limit)
	}
	if r.ContentLength > limit {
		w.Header().Set("Connection", "close") // so that net/http does not wait for the body
		return nil, func() {}, tooLarge
	}
	conn := http.NewResponseController(w)
	conn.SetReadDeadline(time.Now().Add(s.bodyWait))
	counted := &countedBody{Reader: http.MaxBytesReader(w, r.Body, limit), s: s, key: k.ID}
	done = func() { s.addBody(k.ID, -counted.read) }
	body, err = io.ReadAll(counted)
	// After an error the deadline stays, because net/http can read what is left of the body before it answers.
	var tooMany *http.MaxBytesError
	var full tooFast
	switch {
	case errors.As(err, &full):
		w.Header().Set("Connection", "close") // so that net/http does not wait for the rest of the body
		return nil, done, err
	case errors.As(err, &tooMany):
		return nil, done, tooLarge
	case errors.Is(err, os.ErrDeadlineExceeded):
		return nil, done, bad("The body did not arrive within %s.", s.bodyWait)
	case err != nil:
		return nil, done, bad("Cannot read the body: %v", err)
	}
	conn.SetReadDeadline(time.Time{})
	return body, done, readable(body)
}

func (s *server) serveCall(w http.ResponseWriter, r *http.Request, format string) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	if err := allowQuery(r.URL.RawQuery); err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	if e := r.Header.Get("Content-Encoding"); e != "" {
		s.refuse(w, k.Name, refusal{415, "invalid_request_error", "Send the body without " + e + " compression."})
		return
	}
	body, done, err := s.readBody(w, r, k)
	defer done()
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	q, err := readRequest(format, body)
	if err != nil {
		s.refuse(w, k.Name, refusal{400, "invalid_request_error", err.Error()})
		return
	}
	if err := k.Restrictions.allowOutput(format, q); err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	convKey, hasConv, useAffinity := conversationKey(k.ID, format, q.model, q.fields)
	candidates, err := s.routes(r.Context(), k, format, q.model, convKey, useAffinity)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	if len(k.Models) > 0 && q.picks != "" {
		s.refuse(w, k.Name, refusal{403, "permission_error", "This key is limited to certain models, so it cannot use " + q.picks + "."})
		return
	}
	// The primary backend decides whether the request is allowed. Another one that cannot take it is
	// skipped, wherever a cooldown or an earlier turn has put it in the order.
	var eligible []candidate
	var unsuitable error
	for _, to := range candidates {
		var no error
		if q.strictErr != nil && !to.backendHasPrices {
			no = refusal{400, "invalid_request_error", q.strictErr.Error()}
		} else if to.price.free() && !k.limitsTokens() {
			no = freeNeedsTokenLimit(to.model)
		}
		if no == nil {
			cq := q
			if format != formatEmbeddings && !cq.hasMaxOutput && to.outputTokenLimit > 0 {
				cq.maxOutput = satMul(max(to.outputTokenLimit, cq.elsewhereMax), cq.candidateCount)
			}
			eligible = append(eligible, candidate{to: to, req: cq})
			continue
		}
		unsuitable = no
		if to.primary {
			eligible = nil
			break
		}
	}
	if len(eligible) == 0 {
		s.refuse(w, k.Name, unsuitable)
		return
	}

	s.serveCandidates(w, r, k, format, eligible, convKey, hasConv, s.refuse)
}

// candidate is a route that can take the call, with the request as it goes there.
type candidate struct {
	to     route
	req    request
	suffix string // the path and query on a Gemini backend
}

// serveCandidates tries the candidates in order until one answers. When none is left, the caller gets the
// last backend's error, or else why no call could be held. refuse writes a refusal in the caller's format.
func (s *server) serveCandidates(w http.ResponseWriter, r *http.Request, k key, format string, eligible []candidate, convKey [32]byte, hasConv bool, refuse func(http.ResponseWriter, string, error)) {
	kid := k.ID
	var holdErr error
	var passOn func() // writes the last backend's error, for when no other backend can be tried
	for i, cand := range eligible {
		to, q := cand.to, cand.req
		if len(q.fallbacks) > 0 && format != formatEmbeddings {
			fbs := slices.Clone(q.fallbacks)
			for j := range fbs {
				if !fbs[j].hasBound {
					limit := s.outputLimitForModel(r.Context(), to, fbs[j].model)
					if limit == 0 {
						limit = defaultMaxOutput
					}
					fbs[j].maxOutput = satMul(max(limit, fbs[j].elsewhere, q.elsewhereMax), q.candidateCount)
				}
			}
			q.fallbacks = fbs
		}
		most := q.most(to.model)
		dearest := to.price.dearest(most.promptTokens())
		for _, fb := range q.fallbacks {
			if fb.model != "" {
				p, _ := s.priceForModel(r.Context(), to, fb.model)
				dearest = maxDearest(dearest, p.dearest(most.promptTokens()))
			}
		}
		if q.hasFallbacks && to.backend.Estimate != nil {
			dearest = maxDearest(dearest, to.backend.Estimate.dearest(most.promptTokens()))
		}
		c := call{KeyID: &kid, Format: format, ModelAsked: label(q.model), ModelSent: to.model, Backend: to.backend.Name, Program: program(r), Tokens: most.total(), Cost: dearest.cost(most)}
		var remainingUSD *usd
		var err error
		if c.ID, remainingUSD, err = s.store.hold(r.Context(), c, s.now()); err != nil {
			holdErr = err
			if to.primary || !overLimit(err) {
				break
			}
			continue
		}
		o := s.attempt(w, r, k.Name, cand, c, remainingUSD, i < len(eligible)-1)
		if o.retryable {
			s.markCooldown(to.backend.Name, o.retryAfter)
			passOn = o.passOn
			continue
		}
		if o.status >= 200 && o.status < 300 {
			s.clearCooldown(to.backend.Name)
			if hasConv {
				s.setAffinity(convKey, to.backend.Name, to.model)
			}
		}
		return
	}
	if passOn != nil && (holdErr == nil || overLimit(holdErr)) {
		passOn()
		return
	}
	refuse(w, k.Name, holdErr)
}

// attempt sends one held call to its backend and records what it used.
func (s *server) attempt(w http.ResponseWriter, r *http.Request, keyName string, cand candidate, c call, remainingUSD *usd, canFallback bool) outcome {
	s.running.Add(1)
	// Deferred calls run last first, so the call is canceled before it stops counting as running.
	defer s.running.Done()
	// The call outlives the caller's connection, so hanging up does not hide what it used.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(r.Context()), maxCall)
	defer cancel()
	o := s.forwardAt(ctx, w, r, keyName, cand.req, c, cand.to, cand.suffix, remainingUSD, canFallback)
	asRequested(&o, c.Format, cand.req)
	s.finish(ctx, c, cand.to, o)
	return o
}

// asRequested takes from the request what sets the price and the answer does not confirm: the speed and
// the geography. Outside Gemini, an answer that names a cheaper one does not lower the price.
func asRequested(o *outcome, format string, q request) {
	// Google names the tier that it served, which can be lower than the one asked for, so a Gemini answer
	// that names a tier is believed.
	if q.fast && !o.Fast && (format != formatGemini || o.Speed == "") {
		o.Fast = true
		if o.Speed == "" {
			o.Speed = q.speed
		}
	}
	// Nothing says whether the dearer fallback answered, so the call counts as if it did.
	o.Fast = o.Fast || (q.fallbackFast && o.Speed == "")
	if q.usGeo && !o.USGeo {
		o.USGeo = true
		if o.InferenceGeo == "" {
			o.InferenceGeo = q.inferenceGeo
		}
	}
	for j := range o.iterations {
		o.iterations[j].Fast = o.Fast
		o.iterations[j].USGeo = o.USGeo
	}
}

func freeNeedsTokenLimit(model string) error {
	return refusal{403, "permission_error", model + " costs nothing, so a limit in dollars never stops it. This key needs a limit in tokens to use it."}
}

// overLimit reports whether a hold was refused because the call does not fit in what the key has left.
func overLimit(err error) bool {
	var r refusal
	return errors.As(err, &r) && (r.status == http.StatusPaymentRequired || r.status == http.StatusTooManyRequests)
}

// program names the caller's software, for the record.
func program(r *http.Request) string {
	return label(r.UserAgent())
}

// label cuts a name that a caller or a backend chose to a length worth recording. Postgres accepts no zero
// byte in a text, and a call with one could never be settled.
func label(s string) string {
	p := []rune(strings.ReplaceAll(s[:min(len(s), 800)], "\x00", ""))
	return string(p[:min(len(p), 200)])
}

// outcome is how a forwarded call ended.
type outcome struct {
	status int
	// notRun is set when the backend cannot have done any work for the call.
	notRun bool
	// retryable is set when no headers or body were sent to the caller and another candidate may be tried.
	retryable  bool
	retryAfter string
	passOn     func() // writes the backend's error to the caller; set when retryable
	reported
}

func setCallHeaders(w http.ResponseWriter, callID int64, remainingUSD *usd) {
	w.Header().Set("X-Inference-Control-Call", fmt.Sprint(callID))
	if remainingUSD != nil {
		w.Header().Set("X-Inference-Control-Remaining-USD", remainingUSD.String())
	}
}

func (s *server) forwardAt(ctx context.Context, w http.ResponseWriter, r *http.Request, keyName string, q request, c call, to route, upstreamSuffix string, remainingUSD *usd, canFallback bool) outcome {
	body := [][]byte{q.body}
	if c.Format != formatGemini && to.model != q.model {
		body = q.modelAt.replace(q.body, to.model)
	}
	var targetURL string
	if c.Format == formatGemini {
		targetURL = to.backend.BaseURL + upstreamSuffix
	} else {
		targetURL = to.backend.BaseURL + r.URL.Path
		if r.URL.RawQuery != "" {
			targetURL += "?" + r.URL.RawQuery
		}
	}
	ctx, abandon := context.WithCancel(ctx)
	defer abandon()
	req, err := post(ctx, targetURL, body)
	if err == nil {
		if c.Format == formatGemini {
			copyHeaders(req.Header, r.Header, geminiForwardedHeaders)
		} else {
			copyHeaders(req.Header, r.Header, forwardedHeaders)
			if c.Format == formatAnthropic && req.Header.Get("Anthropic-Version") == "" {
				req.Header.Set("Anthropic-Version", anthropicVersion)
			}
		}
		err = s.authorize(req.Header, to.backend)
	}
	refuse := func(err error) {
		setCallHeaders(w, c.ID, remainingUSD)
		if c.Format == formatGemini {
			s.refuseGemini(w, keyName, err)
		} else {
			s.refuse(w, keyName, err)
		}
	}
	if err != nil {
		if canFallback && r.Context().Err() == nil {
			s.log.Warn("cannot prepare request for backend", "call", c.ID, "backend", to.backend.Name, "error", err)
			return outcome{notRun: true, retryable: true, passOn: func() { refuse(err) }}
		}
		refuse(err)
		return outcome{notRun: true}
	}
	// The timer covers only the wait for the headers. Transport.ResponseHeaderTimeout would cover plain
	// answers too.
	var headerTimer *time.Timer
	if q.stream || strings.Contains(upstreamSuffix, ":streamGenerateContent") {
		headerTimer = time.AfterFunc(s.headerWait, abandon)
	}
	resp, err := s.client.Do(req)
	if headerTimer != nil && !headerTimer.Stop() {
		// The context is canceled or about to be, so headers that arrived as the time ran out have no body
		// that can be read.
		if err == nil {
			resp.Body.Close()
		}
		err = fmt.Errorf("no response headers within %s", s.headerWait)
	}
	if err != nil {
		s.log.Warn("the backend did not answer", "call", c.ID, "backend", to.backend.Name, "error", err)
		// When the connection was never made, the backend did nothing. After that, it may have.
		var op *net.OpError
		notRun := errors.As(err, &op) && op.Op == "dial"
		apiErr := refusal{502, "api_error", to.backend.Name + " did not answer."}
		if canFallback && r.Context().Err() == nil {
			return outcome{notRun: notRun, retryable: true, passOn: func() { refuse(apiErr) }}
		}
		refuse(apiErr)
		return outcome{notRun: notRun}
	}
	defer resp.Body.Close()

	writeHead := func() {
		copyHeaders(w.Header(), resp.Header, returnedHeaders)
		setCallHeaders(w, c.ID, remainingUSD)
		w.Header().Set("X-Inference-Backend", to.backend.Name)
		w.Header().Set("X-Inference-Model", to.model)
	}
	read := &reader{format: c.Format, stream: c.Format != formatEmbeddings && strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream"), status: resp.StatusCode}
	result := func(broke bool) outcome {
		o := outcome{status: resp.StatusCode, reported: read.done()}
		o.finished = o.finished && !broke
		o.notRun = resp.StatusCode >= 300 && !mayHaveRun(resp.StatusCode) && !o.hasUsage && !o.corruptUsage
		return o
	}

	var prefix []byte
	retryable := isRetryableStatus(resp.StatusCode)
	if canFallback && r.Context().Err() == nil && (retryable || resp.StatusCode == 400 || resp.StatusCode == 403) {
		var rerr error
		prefix, rerr = io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
		if retryable || isOutOfCreditBody(prefix) {
			read.Write(prefix)
			o := result(rerr != nil)
			o.retryable, o.retryAfter = true, resp.Header.Get("Retry-After")
			o.passOn = func() {
				writeHead()
				w.Header().Del("Content-Length") // the body kept here can be shorter
				w.WriteHeader(resp.StatusCode)
				w.Write(prefix)
			}
			return o
		}
	}

	writeHead()
	w.WriteHeader(resp.StatusCode)

	flush := http.NewResponseController(w)
	gone := false
	broke := false
	var bodyReader io.Reader = resp.Body
	if len(prefix) > 0 {
		bodyReader = io.MultiReader(bytes.NewReader(prefix), resp.Body)
	}
	buf := make([]byte, 32<<10)
	for {
		n, err := bodyReader.Read(buf)
		if n > 0 {
			read.Write(buf[:n])
			// A caller that has hung up gets nothing more, and the answer is still read to its end.
			if !gone {
				// A caller that stops reading must not hold up the answer, whose use is not known until its end.
				flush.SetWriteDeadline(time.Now().Add(maxWrite))
				_, werr := w.Write(buf[:n])
				gone = werr != nil || flush.Flush() != nil
			}
		}
		if err != nil {
			if broke = err != io.EOF; broke {
				s.log.Warn("the answer broke off", "call", c.ID, "backend", to.backend.Name, "error", err)
			}
			break
		}
	}
	return result(broke)
}

// mayHaveRun reports whether a backend can answer with this error after it, or a server behind it, has
// done work that it bills for.
func mayHaveRun(status int) bool {
	return status == http.StatusRequestTimeout || status == http.StatusInternalServerError || status == http.StatusGatewayTimeout
}

// finish records what the call used and returns the settled record. c comes with the most it could
// have used, which stands when the backend did not say, or when its answer broke off before the final count.
func (s *server) finish(ctx context.Context, c call, to route, o outcome) call {
	end := s.now()
	c.EndedAt, c.Status, c.ModelAnswered = &end, o.status, label(o.model)
	c.CostSource = costHeld
	switch {
	case o.notRun, c.Tokens == 0: // only a count of tokens holds none, and it is free
		c.Tokens, c.Cost, c.CostSource = 0, 0, costNone
	case o.hasUsage && o.finished && (o.hasCost || !o.unknownToolFee):
		c.Input, c.CacheRead, c.CacheWrite, c.CacheWrite1h, c.Output = o.Input, o.CacheRead, o.CacheWrite, o.CacheWrite1h, o.Output
		c.WebSearches, c.Speed, c.InferenceGeo = o.WebSearches, label(o.Speed), label(o.InferenceGeo)
		c.Tokens = o.total()
		if o.hasCost {
			c.Cost, c.CostSource = o.cost, costReported
		} else if len(o.iterations) > 0 {
			var total usd
			src := costSet
			for i, it := range o.iterations {
				modelID := it.Model
				if modelID == "" {
					modelID = o.model
				}
				p, ssrc := s.priceForModel(ctx, to, modelID)
				total = addUSD(total, p.cost(it.usage))
				if i == 0 || costRank(ssrc) > costRank(src) {
					src = ssrc
				}
			}
			c.Cost = addUSD(total, to.price.webSearchCost(o.WebSearches))
			c.CostSource = src
		} else {
			p, src := s.priceForModel(ctx, to, o.model)
			c.Cost, c.CostSource = p.cost(o.usage), src
		}
	}
	// A cost near the end of an int64 would stop the sums of the key and of the metrics.
	c.Cost = min(c.Cost, usd(ceiling))
	c.CostEstimated = isEstimate(c.CostSource)
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()
	if err := s.store.settle(ctx, c); err != nil {
		s.log.Error("cannot record a call, which keeps counting the most it could use", "call", c.ID, "error", err)
	}
	return c
}

type listedModel struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Type    string   `json:"type"`
	Name    string   `json:"name"`
	Backend string   `json:"backend"`
	Formats []string `json:"formats"`
}

type modelListResponse struct {
	Object  string        `json:"object"`
	Data    []listedModel `json:"data"`
	HasMore bool          `json:"has_more"`
}

// serveModels lists the models the key may use, in the shape of OpenAI's and Anthropic's lists.
func (s *server) serveModels(w http.ResponseWriter, r *http.Request) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	backends, err := s.store.backends(r.Context())
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	data := []listedModel{}
	for _, b := range backends {
		if len(k.Backends) > 0 && !contains(k.Backends, b.Name) {
			continue
		}
		models, err := s.modelsOf(r.Context(), b, time.Hour)
		if err != nil {
			continue // modelsOf logged it, and the other backends still have models to list
		}
		for _, m := range models {
			if k.allows(m.ID) {
				data = append(data, listedModel{b.Name + "/" + m.ID, "model", "model", commonName(m.ID), b.Name, b.Formats})
			}
		}
	}
	writeJSON(w, 200, modelListResponse{Object: "list", Data: data, HasMore: false})
}

func parseCallsPagination(r *http.Request) (before int64, limit int) {
	num := func(name string) int64 { n, _ := strconv.ParseInt(r.URL.Query().Get(name), 10, 64); return n }
	n := num("limit")
	if n < 1 || n > 1000 {
		n = 100
	}
	return num("before"), int(n)
}

func (s *server) serveKey(w http.ResponseWriter, r *http.Request) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	status, err := s.store.keyStatus(r.Context(), k, s.now())
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	writeJSON(w, 200, status)
}

func (s *server) serveCalls(w http.ResponseWriter, r *http.Request) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	before, n := parseCallsPagination(r)
	c, err := s.store.calls(r.Context(), k.ID, before, n)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	writeJSON(w, 200, map[string]any{"calls": c})
}

func (s *server) serveCallByID(w http.ResponseWriter, r *http.Request) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		s.refuse(w, k.Name, missing)
		return
	}
	c, err := s.store.settledCall(r.Context(), k.ID, id)
	if notFound(err) {
		s.refuse(w, k.Name, missing)
		return
	}
	if err != nil {
		s.refuse(w, k.Name, err)
		return
	}
	writeJSON(w, 200, c)
}

const (
	checkInterval = 24 * time.Hour
	checkPoll     = 15 * time.Minute
)

// checkDue re-runs the checks on every backend that was last checked at least a day ago. A backend that
// fails stays in use; the failure is logged and recorded for GET /api/backends.
func (s *server) checkDue(ctx context.Context) {
	backends, err := s.store.backends(ctx)
	if err != nil {
		s.log.Error("cannot list backends for daily check", "error", err)
		return
	}
	for _, b := range backends {
		if ctx.Err() != nil {
			return
		}
		if s.now().Sub(b.CheckedAt) < checkInterval {
			continue
		}
		bctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
		models, err := s.listModels(bctx, b)
		if err == nil {
			s.mu.Lock()
			s.lists[b.Name] = modelList{models: models, at: s.now()}
			s.mu.Unlock()
			err = s.checkBackend(bctx, b, models)
		}
		cancel()
		msg := ""
		if err != nil {
			msg = err.Error()
			s.log.Warn("daily backend check failed", "backend", b.Name, "error", msg)
		}
		if err := s.store.recordCheck(ctx, b.Name, b.CheckedAt, s.now(), msg); err != nil {
			s.log.Error("cannot record backend check", "backend", b.Name, "error", err)
		}
	}
}

func (s *server) watchBackends(ctx context.Context, every time.Duration) {
	s.checkDue(ctx)
	tick := time.NewTicker(every)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			s.checkDue(ctx)
		}
	}
}

// rawRequestPath returns the raw path portion before any query string so ServeMux/URL cleaning cannot
// disguise dot-segments or percent-encoded slashes.
func rawRequestPath(r *http.Request) string {
	if r.RequestURI != "" && strings.HasPrefix(r.RequestURI, "/") {
		p, _, _ := strings.Cut(r.RequestURI, "?")
		return p
	}
	if r.URL.RawPath != "" {
		return r.URL.RawPath
	}
	return r.URL.Path
}

func (s *server) serveGemini(w http.ResponseWriter, r *http.Request) {
	rawPath := rawRequestPath(r)
	if strings.Contains(rawPath, "%") {
		s.refuseGemini(w, "", refusal{400, "invalid_request_error", "Percent-encoded characters are not allowed in Gemini paths."})
		return
	}
	if rawPath == "/v1beta/models" {
		if r.Method != "GET" {
			s.refuseGemini(w, "", refusal{405, "invalid_request_error", "GET is required for /v1beta/models."})
			return
		}
		for param := range r.URL.Query() {
			switch param {
			case "key", "pageSize", "pageToken":
			default:
				s.refuseGemini(w, "", refusal{400, "invalid_request_error", fmt.Sprintf("Query parameter %q is not supported.", param)})
				return
			}
		}
		s.serveGeminiModels(w, r)
		return
	}
	rest, ok := strings.CutPrefix(rawPath, "/v1beta/models/")
	if !ok {
		s.refuseGemini(w, "", refusal{404, "not_found_error", "This Gemini endpoint is not supported."})
		return
	}
	modelPart, action, hasColon := strings.Cut(rest, ":")
	if !hasColon || !validGeminiModelID(modelPart) {
		s.refuseGemini(w, "", refusal{404, "not_found_error", "This Gemini endpoint is not supported."})
		return
	}
	if action != "generateContent" && action != "streamGenerateContent" && action != "countTokens" {
		s.refuseGemini(w, "", refusal{404, "not_found_error", "This Gemini method is not supported."})
		return
	}
	if r.Method != "POST" {
		s.refuseGemini(w, "", refusal{405, "invalid_request_error", "POST is required for " + action + "."})
		return
	}
	upstreamSuffix := "/v1beta/models/"
	altSSE := false
	for param, vals := range r.URL.Query() {
		switch param {
		case "key":
		case "alt":
			if action != "streamGenerateContent" || len(vals) != 1 || vals[0] != "sse" {
				s.refuseGemini(w, "", refusal{400, "invalid_request_error", "Only alt=sse is supported on streamGenerateContent."})
				return
			}
			altSSE = true
		default:
			s.refuseGemini(w, "", refusal{400, "invalid_request_error", fmt.Sprintf("Query parameter %q is not supported.", param)})
			return
		}
	}

	k, err := s.callerFrom(r, true)
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	if e := r.Header.Get("Content-Encoding"); e != "" {
		s.refuseGemini(w, k.Name, refusal{415, "invalid_request_error", "Send the body without " + e + " compression."})
		return
	}
	body, done, err := s.readBody(w, r, k)
	defer done()
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	if action == "countTokens" {
		s.serveGeminiCountTokens(w, r, k, modelPart, body)
		return
	}

	q, err := readRequest(formatGemini, body)
	if err != nil {
		s.refuseGemini(w, k.Name, refusal{400, "invalid_request_error", err.Error()})
		return
	}
	q.model = modelPart
	if q.bodyModel != "" && !sameModel(strings.TrimPrefix(q.bodyModel, "models/"), modelPart) {
		s.refuseGemini(w, k.Name, refusal{400, "invalid_request_error", "The model in the body does not match the model in the URL path."})
		return
	}
	if err := k.Restrictions.allowOutput(formatGemini, q); err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	convKey, hasConv, useAffinity := conversationKey(k.ID, formatGemini, modelPart, q.fields)
	candidates, err := s.routes(r.Context(), k, formatGemini, modelPart, convKey, useAffinity)
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	if len(k.Models) > 0 && q.picks != "" {
		s.refuseGemini(w, k.Name, refusal{403, "permission_error", "This key is limited to certain models, so it cannot use " + q.picks + "."})
		return
	}
	// As in serveCall, only the primary backend can refuse the request.
	var eligible []candidate
	var unsuitable error
	for _, to := range candidates {
		var no error
		if !validGeminiModelID(to.model) {
			no = refusal{500, "api_error", "The routed model name is not valid."}
		} else if to.price.free() && !k.limitsTokens() {
			no = freeNeedsTokenLimit(to.model)
		} else if !q.hasMaxOutput && to.outputTokenLimit <= 0 {
			no = refusal{400, "invalid_request_error", "The request sets no maxOutputTokens and the model lists no outputTokenLimit, so its output cannot be bounded."}
		}
		if no != nil {
			unsuitable = no
			if to.primary {
				eligible = nil
				break
			}
			continue
		}
		cq := q
		if !cq.hasMaxOutput {
			cq.maxOutput = satMul(max(to.outputTokenLimit, cq.thinkingBudget), cq.candidateCount)
		}
		if cq.wantsImageOut {
			cq.maxOutput = max(cq.maxOutput, geminiImageTokens*cq.candidateCount)
		}
		suffix := upstreamSuffix + to.model + ":" + action
		if altSSE {
			suffix += "?alt=sse"
		}
		eligible = append(eligible, candidate{to: to, req: cq, suffix: suffix})
	}
	if len(eligible) == 0 {
		s.refuseGemini(w, k.Name, unsuitable)
		return
	}

	s.serveCandidates(w, r, k, formatGemini, eligible, convKey, hasConv, s.refuseGemini)
}

func (s *server) serveGeminiCountTokens(w http.ResponseWriter, r *http.Request, k key, modelPart string, body []byte) {
	fields, err := geminiFields(body)
	if err != nil {
		s.refuseGemini(w, k.Name, refusal{400, "invalid_request_error", err.Error()})
		return
	}
	if f, ok := fields["cachedContent"]; ok && !isNullRaw(f.raw) {
		s.refuseGemini(w, k.Name, refusal{400, "invalid_request_error", "cachedContent is not supported."})
		return
	}
	all, err := s.store.backends(r.Context())
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	matches, _, err := s.lookup(r.Context(), all, k, formatGemini, modelPart)
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	to := matches[0]
	if !validGeminiModelID(to.model) {
		s.refuseGemini(w, k.Name, refusal{500, "api_error", "The routed model name is not valid."})
		return
	}
	// The count is free, so it holds nothing. It is held and recorded because it takes from the backend's quota.
	c := call{KeyID: &k.ID, Format: formatGemini, ModelAsked: modelPart, ModelSent: to.model, Backend: to.backend.Name, Program: program(r)}
	var remainingUSD *usd
	if c.ID, remainingUSD, err = s.store.hold(r.Context(), c, s.now()); err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	s.attempt(w, r, k.Name, candidate{to: to, req: request{body: body}, suffix: "/v1beta/models/" + to.model + ":countTokens"}, c, remainingUSD, false)
}

func (s *server) serveGeminiModels(w http.ResponseWriter, r *http.Request) {
	k, err := s.callerFrom(r, true)
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	backends, err := s.store.backends(r.Context())
	if err != nil {
		s.refuseGemini(w, k.Name, err)
		return
	}
	var out []json.RawMessage
	seen := map[string]bool{}
	for _, b := range backends {
		if !contains(b.Formats, formatGemini) || (len(k.Backends) > 0 && !contains(k.Backends, b.Name)) {
			continue
		}
		models, err := s.modelsOf(r.Context(), b, time.Hour)
		if err != nil {
			continue
		}
		for _, m := range models {
			if !k.allows(m.ID) || seen[m.ID] {
				continue
			}
			seen[m.ID] = true
			if len(m.geminiRaw) > 0 {
				out = append(out, m.geminiRaw)
			} else {
				b, _ := json.Marshal(map[string]any{"name": "models/" + m.ID})
				out = append(out, b)
			}
		}
	}
	if out == nil {
		out = []json.RawMessage{}
	}
	writeJSON(w, 200, map[string]any{"models": out})
}
