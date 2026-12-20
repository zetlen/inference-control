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
	"strings"
	"sync"
	"time"
)

const (
	formatAnthropic = "anthropic"
	formatResponses = "responses"
	formatChat      = "chat"
)

// callPaths are the paths a call can have, which are the same on this server and on a backend.
var callPaths = map[string]string{
	"/v1/messages":         formatAnthropic,
	"/v1/responses":        formatResponses,
	"/v1/chat/completions": formatChat,
}

var formatPaths = map[string]string{
	formatAnthropic: "/v1/messages",
	formatResponses: "/v1/responses",
	formatChat:      "/v1/chat/completions",
}

const (
	maxBody = 64 << 20
	// maxCall ends a call whose backend never finishes, and then the call counts the most it could use.
	maxCall = 30 * time.Minute
	// maxWrite is how long a caller may take to accept a piece of the answer.
	maxWrite = time.Minute
)

type server struct {
	store      *store
	adminToken string
	env        func(string) string
	now        func() time.Time
	client     *http.Client
	log        *slog.Logger

	running sync.WaitGroup // the calls whose use is not recorded yet
	mu      sync.Mutex
	lists   map[string]modelList
}

func newServer(st *store, adminToken string, env func(string) string, now func() time.Time, log *slog.Logger) *server {
	return &server{store: st, adminToken: adminToken, env: env, now: now, log: log, lists: map[string]modelList{},
		// A redirect could carry the backend's credential to another host.
		client: &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}
}

func (s *server) handler() http.Handler {
	mux := http.NewServeMux()
	for p, format := range callPaths {
		mux.HandleFunc("POST "+p, func(w http.ResponseWriter, r *http.Request) { s.serveCall(w, r, format) })
	}
	mux.HandleFunc("GET /v1/models", s.serveModels)
	s.adminRoutes(mux)
	return mux
}

// refuse answers in a shape both makers' clients read: Anthropic's reads type and error, OpenAI's reads error.message.
func (s *server) refuse(w http.ResponseWriter, err error) {
	r := refusal{500, "api_error", "The gateway failed. Its log says why."}
	if !errors.As(err, &r) {
		s.log.Error("request failed", "error", err)
	}
	writeJSON(w, r.status, map[string]any{"type": "error", "error": map[string]string{"type": r.kind, "message": r.msg}})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// caller returns the key a request carries.
func (s *server) caller(r *http.Request) (key, error) {
	secret := r.Header.Get("X-Api-Key")
	if b, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer "); ok {
		secret = b
	}
	if secret == "" {
		return key{}, refusal{401, "authentication_error", "Send a key as \"Authorization: Bearer KEY\" or \"x-api-key: KEY\"."}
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
		return fmt.Errorf("credential_env must start with %s", credentialPrefix)
	}
	secret := s.env(b.CredentialEnv)
	if secret == "" {
		return fmt.Errorf("the variable %s is not set", b.CredentialEnv)
	}
	if b.Auth == "x-api-key" {
		h.Set("X-Api-Key", secret)
	} else {
		h.Set("Authorization", "Bearer "+secret)
	}
	return nil
}

// notForwarded are the headers that belong to one connection, the caller's credentials, and
// Accept-Encoding: the transport asks for compression itself, so the answer arrives here readable.
var notForwarded = []string{"Connection", "Keep-Alive", "Proxy-Authenticate", "Proxy-Authorization", "Te", "Trailer", "Transfer-Encoding", "Upgrade",
	"Authorization", "X-Api-Key", "Cookie", "Accept-Encoding", "Content-Length"}

func (s *server) serveCall(w http.ResponseWriter, r *http.Request, format string) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, err)
		return
	}
	if e := r.Header.Get("Content-Encoding"); e != "" {
		s.refuse(w, refusal{415, "invalid_request_error", "Send the body without " + e + " compression."})
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
	if err != nil {
		s.refuse(w, refusal{400, "invalid_request_error", "Cannot read the body: " + err.Error()})
		return
	}
	q, err := readRequest(format, body)
	if err != nil {
		s.refuse(w, refusal{400, "invalid_request_error", err.Error()})
		return
	}
	to, err := s.route(r.Context(), k, format, q.model)
	if err != nil {
		s.refuse(w, err)
		return
	}
	if len(k.Models) > 0 && q.picks != "" {
		s.refuse(w, refusal{403, "permission_error", "This key is limited to certain models, so it cannot use " + q.picks + "."})
		return
	}
	if q.strictErr != nil && !to.backendHasPrices {
		s.refuse(w, refusal{400, "invalid_request_error", q.strictErr.Error()})
		return
	}
	if to.price.free() && !k.limitsTokens() {
		s.refuse(w, refusal{403, "permission_error", to.model + " costs nothing, so a limit in dollars never stops it. This key needs a limit in tokens to use it."})
		return
	}

	dearest := to.price.dearest()
	if q.hasFallbacks && to.backend.Estimate != nil {
		dearest = maxDearest(dearest, to.backend.Estimate.dearest())
	}
	expected := q.expected()
	kid := k.ID
	c := call{KeyID: &kid, Format: format, ModelAsked: q.model, ModelSent: to.model, Backend: to.backend.Name, Program: program(r), Tokens: expected.total(), Cost: dearest.cost(expected)}
	if c.ID, err = s.store.hold(r.Context(), c, s.now()); err != nil {
		s.refuse(w, err)
		return
	}
	s.running.Add(1)
	defer s.running.Done()

	// The call outlives the caller's connection, so hanging up does not hide what it used.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(r.Context()), maxCall)
	defer cancel()
	o := s.forward(ctx, w, r, q, c, to)
	if q.fast && !o.Fast {
		o.Fast = true
		if o.Speed == "" {
			o.Speed = q.speed
		}
	}
	if q.usGeo && !o.USGeo {
		o.USGeo = true
		if o.InferenceGeo == "" {
			o.InferenceGeo = q.inferenceGeo
		}
	}
	for i := range o.iterations {
		o.iterations[i].Fast = o.Fast
		o.iterations[i].USGeo = o.USGeo
	}
	c.Tokens, c.Cost = q.most().total(), dearest.cost(q.most())
	s.finish(ctx, c, to, o)
}

// program names the caller's software, for the record.
func program(r *http.Request) string {
	p := []rune(r.UserAgent())
	return string(p[:min(len(p), 200)])
}

// outcome is how a forwarded call ended.
type outcome struct {
	status int
	// notRun is set when the backend cannot have done any work for the call.
	notRun bool
	reported
}

func (s *server) forward(ctx context.Context, w http.ResponseWriter, r *http.Request, q request, c call, to route) outcome {
	body := q.body
	if to.model != q.model {
		body = q.modelAt.replace(body, to.model)
	}
	url := to.backend.BaseURL + r.URL.Path
	if r.URL.RawQuery != "" {
		url += "?" + r.URL.RawQuery
	}
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err == nil {
		req.Header = r.Header.Clone()
		for _, conn := range req.Header.Values("Connection") {
			for h := range strings.SplitSeq(conn, ",") {
				if h = strings.TrimSpace(h); h != "" {
					req.Header.Del(h)
				}
			}
		}
		for _, h := range notForwarded {
			req.Header.Del(h)
		}
		if c.Format == formatAnthropic && req.Header.Get("Anthropic-Version") == "" {
			req.Header.Set("Anthropic-Version", anthropicVersion)
		}
		err = s.authorize(req.Header, to.backend)
	}
	if err != nil {
		s.refuse(w, err)
		return outcome{notRun: true}
	}
	resp, err := s.client.Do(req)
	if err != nil {
		s.log.Warn("the backend did not answer", "call", c.ID, "backend", to.backend.Name, "error", err)
		s.refuse(w, refusal{502, "api_error", to.backend.Name + " did not answer."})
		// When the connection was never made, the backend did nothing. After that, it may have.
		var op *net.OpError
		return outcome{notRun: errors.As(err, &op) && op.Op == "dial"}
	}
	defer resp.Body.Close()

	for n, v := range resp.Header {
		w.Header()[n] = v
	}
	for _, h := range []string{"Connection", "Keep-Alive", "Transfer-Encoding", "Set-Cookie"} {
		w.Header().Del(h)
	}
	w.Header().Set("X-Inference-Call", fmt.Sprint(c.ID))
	w.Header().Set("X-Inference-Backend", to.backend.Name)
	w.Header().Set("X-Inference-Model", to.model)
	w.WriteHeader(resp.StatusCode)

	read := &reader{format: c.Format, stream: strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream")}
	flush := http.NewResponseController(w)
	gone := false
	broke := false
	buf := make([]byte, 32<<10)
	for {
		n, err := resp.Body.Read(buf)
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
	o := outcome{status: resp.StatusCode, reported: read.done()}
	o.finished = o.finished && !broke
	o.notRun = resp.StatusCode >= 300 && !o.hasUsage && !o.corruptUsage
	return o
}

// finish records what the call used and returns the settled record. c comes with the most it could
// have used, which stands when the backend did not say, or when its answer broke off before the final count.
func (s *server) finish(ctx context.Context, c call, to route, o outcome) call {
	end := s.now()
	c.EndedAt, c.Status, c.ModelAnswered = &end, o.status, o.model
	c.CostSource = costHeld
	switch {
	case o.notRun:
		c.Tokens, c.Cost, c.CostSource = 0, 0, costNone
	case o.hasUsage && o.finished && (o.hasCost || !o.unknownToolFee):
		c.Input, c.CacheRead, c.CacheWrite, c.CacheWrite1h, c.Output = o.Input, o.CacheRead, o.CacheWrite, o.CacheWrite1h, o.Output
		c.WebSearches, c.Speed, c.InferenceGeo = o.WebSearches, o.Speed, o.InferenceGeo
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
	c.CostEstimated = isEstimate(c.CostSource)
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()
	if err := s.store.settle(ctx, c); err != nil {
		s.log.Error("cannot record a call, which keeps counting the most it could use", "call", c.ID, "error", err)
	}
	return c
}

// serveModels lists the models the key may use, in the shape of OpenAI's and Anthropic's lists.
func (s *server) serveModels(w http.ResponseWriter, r *http.Request) {
	k, err := s.caller(r)
	if err != nil {
		s.refuse(w, err)
		return
	}
	backends, err := s.store.backends(r.Context())
	if err != nil {
		s.refuse(w, err)
		return
	}
	type model struct {
		ID      string   `json:"id"`
		Object  string   `json:"object"`
		Type    string   `json:"type"`
		Name    string   `json:"name"`
		Backend string   `json:"backend"`
		Formats []string `json:"formats"`
	}
	data := []model{}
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
				data = append(data, model{b.Name + "/" + m.ID, "model", "model", commonName(m.ID), b.Name, b.Formats})
			}
		}
	}
	writeJSON(w, 200, map[string]any{"object": "list", "data": data, "has_more": false})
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
			s.lists[b.Name] = modelList{models, s.now()}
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
