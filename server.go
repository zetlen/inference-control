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

const (
	maxBody = 64 << 20
	// maxCall ends a call whose backend never finishes, and then the call counts the most it could use.
	maxCall = 30 * time.Minute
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

// authorize sets the backend's credential.
func (s *server) authorize(h http.Header, b backend) error {
	if b.Auth == "none" {
		return nil
	}
	secret := s.env(b.CredentialEnv)
	if secret == "" {
		return fmt.Errorf("the variable %s, with the credential of %s, is not set", b.CredentialEnv, b.Name)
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
	if to.price.free() && !k.limitsTokens() {
		s.refuse(w, refusal{403, "permission_error", to.model + " costs nothing, so a limit in dollars never stops it. This key needs a limit in tokens to use it."})
		return
	}

	most := q.most()
	held := to.price
	held.Input = held.highest()
	c := call{KeyID: k.ID, Format: format, ModelAsked: q.model, ModelSent: to.model, Backend: to.backend.Name, Program: program(r), Tokens: most.total(), Cost: held.cost(most)}
	if c.ID, err = s.store.hold(r.Context(), c, s.now()); err != nil {
		s.refuse(w, err)
		return
	}
	s.running.Add(1)
	defer s.running.Done()

	// The call outlives the caller's connection, so hanging up does not hide what it used.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(r.Context()), maxCall)
	defer cancel()
	s.finish(ctx, c, to, s.forward(ctx, w, r, q, c, to))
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
		for _, h := range notForwarded {
			req.Header.Del(h)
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
	buf := make([]byte, 32<<10)
	for {
		n, err := resp.Body.Read(buf)
		if n > 0 {
			read.Write(buf[:n])
			// A caller that has hung up gets nothing more, and the answer is still read to its end.
			if !gone {
				_, werr := w.Write(buf[:n])
				gone = werr != nil || flush.Flush() != nil
			}
		}
		if err != nil {
			if err != io.EOF {
				s.log.Warn("the answer broke off", "call", c.ID, "backend", to.backend.Name, "error", err)
			}
			break
		}
	}
	o := outcome{status: resp.StatusCode, reported: read.done()}
	o.notRun = resp.StatusCode >= 300 && !o.hasUsage
	return o
}

// finish records what the call used. With no usage from the backend, the call keeps what was held.
func (s *server) finish(ctx context.Context, c call, to route, o outcome) {
	end := s.now()
	c.EndedAt, c.Status, c.ModelAnswered = &end, o.status, o.model
	c.CostSource = costHeld
	switch {
	case o.notRun:
		c.Tokens, c.Cost, c.CostSource = 0, 0, costNone
	case o.hasUsage:
		c.Input, c.CacheRead, c.CacheWrite, c.Output = o.Input, o.CacheRead, o.CacheWrite, o.Output
		c.Tokens, c.Cost, c.CostSource = o.total(), to.price.cost(o.usage), to.source
		if o.hasCost {
			c.Cost, c.CostSource = o.cost, costReported
		}
	}
	// The call's own time may be used up, and its record must still be written.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
	defer cancel()
	if err := s.store.settle(ctx, c); err != nil {
		s.log.Error("cannot record a call, which keeps counting the most it could use", "call", c.ID, "error", err)
	}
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
