package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"net/http"
	"net/url"
	"path"
	"slices"
	"strings"
	"time"
)

// listed is a model a backend says it has.
type listed struct {
	ID               string
	price            *price   // nil when the list gives none
	outputTokenLimit int64    // Gemini Model.outputTokenLimit when reported
	outputs          []string // what the model answers with, such as text and image, when the list says so
	geminiRaw        json.RawMessage
	router           bool // the list gives it no price of its own, because it picks another model for each call
}

type modelList struct {
	models   []listed
	at       time.Time // zero until the backend has answered once
	failedAt time.Time // when the backend last failed to answer, if it has not answered since
	err      error
}

// listRetry is how long a backend that failed to list its models is left alone. Without it, every call
// that looks at the list, even one for another backend, waits for the failing backend to time out.
const listRetry = time.Minute

// commonName is the name that different spellings of a model share: no maker, and hyphens for dots.
// anthropic/claude-opus-5.5 and claude-opus-5-5 are both claude-opus-5-5.
func commonName(id string) string { return spelling(id[strings.LastIndex(id, "/")+1:]) }

func spelling(id string) string { return strings.ReplaceAll(strings.ToLower(id), ".", "-") }

const maxModelPages = 100

// listModels asks the backend for its models, following cursor pagination until the last page.
// A partial or cut-short list is returned as an error. When embeddings is in formats, it also checks
// /v1/embeddings/models (used by OpenRouter) and merges any models found there.
func (s *server) listModels(ctx context.Context, b backend) ([]listed, error) {
	if contains(b.Formats, formatGemini) {
		return s.listGeminiModels(ctx, b)
	}
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	embeddingsOnly := len(b.Formats) == 1 && b.Formats[0] == formatEmbeddings
	models, status, err := s.fetchModelPages(ctx, b, "/v1/models", embeddingsOnly)
	if err != nil {
		if !(embeddingsOnly && status == http.StatusNotFound) {
			return nil, err
		}
		models = nil
	}
	if !contains(b.Formats, formatEmbeddings) {
		return models, nil
	}
	embModels, embStatus, embErr := s.fetchModelPages(ctx, b, "/v1/embeddings/models", true)
	if embErr != nil {
		if err == nil && (embStatus == http.StatusNotFound || embStatus == http.StatusMethodNotAllowed || embStatus == http.StatusNotImplemented) {
			return models, nil
		}
		return nil, embErr
	}
	return mergeListedModels(models, embModels), nil
}

func mergeListedModels(base, extra []listed) []listed {
	index := make(map[string]int, len(base))
	out := append([]listed{}, base...)
	for i, m := range out {
		index[m.ID] = i
	}
	for _, m := range extra {
		if i, ok := index[m.ID]; ok {
			if out[i].price == nil && m.price != nil {
				out[i].price = m.price
			}
			continue
		}
		index[m.ID] = len(out)
		out = append(out, m)
	}
	return out
}

func (s *server) fetchModelPages(ctx context.Context, b backend, listPath string, allowMissingOutputPrice bool) ([]listed, int, error) {
	type rawOverride struct {
		MinPromptTokens *float64 `json:"min_prompt_tokens"`
		Prompt          string   `json:"prompt"`
		Audio           string   `json:"audio"`
		AudioCache      string   `json:"input_audio_cache"`
		Completion      string   `json:"completion"`
		Read            string   `json:"input_cache_read"`
		Write           string   `json:"input_cache_write"`
		Write1h         string   `json:"input_cache_write_1h"`
	}
	type modelPage struct {
		Data []struct {
			ID           string `json:"id"`
			Architecture struct {
				Outputs []string `json:"output_modalities"`
			} `json:"architecture"`
			Pricing *struct {
				Prompt      string        `json:"prompt"`
				Audio       string        `json:"audio"`
				AudioCache  string        `json:"input_audio_cache"`
				Image       string        `json:"image"`
				Completion  string        `json:"completion"`
				AudioOutput string        `json:"audio_output"`
				ImageOutput string        `json:"image_output"`
				Read        string        `json:"input_cache_read"`
				Write       string        `json:"input_cache_write"`
				Write1h     string        `json:"input_cache_write_1h"`
				WebSearch   string        `json:"web_search"`
				Overrides   []rawOverride `json:"overrides"`
			} `json:"pricing"`
		} `json:"data"`
		HasMore bool   `json:"has_more"`
		LastID  string `json:"last_id"`
	}
	var models []listed
	seenCursors := map[string]bool{}
	afterID := ""
	for page := range maxModelPages {
		u := b.BaseURL + listPath
		if afterID != "" {
			u += "?after_id=" + url.QueryEscape(afterID)
		}
		req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
		if err != nil {
			return nil, 0, err
		}
		// Send Anthropic-Version only for x-api-key backends; OpenRouter switches /v1/models to
		// Anthropic's unpriced shape with [1m] suffixes if it sees that header.
		if b.Auth == "x-api-key" {
			req.Header.Set("Anthropic-Version", anthropicVersion)
		}
		if err := s.authorize(req.Header, b); err != nil {
			return nil, 0, err
		}
		resp, err := s.client.Do(req)
		if err != nil {
			return nil, 0, err
		}
		var list modelPage
		status := resp.StatusCode
		statusText := resp.Status
		var decodeErr error
		if status == 200 {
			decodeErr = json.NewDecoder(resp.Body).Decode(&list)
		}
		resp.Body.Close()
		if status != 200 {
			return nil, status, fmt.Errorf("the list of models answered %s", statusText)
		}
		if decodeErr != nil {
			return nil, status, decodeErr
		}
		for _, m := range list.Data {
			l := listed{ID: m.ID, outputs: m.Architecture.Outputs}
			if p := m.Pricing; p != nil {
				l.router = p.Prompt == "-1"
				in, ok1 := perMillion(p.Prompt)
				out, ok2 := perMillion(p.Completion)
				if allowMissingOutputPrice && p.Completion == "" {
					out, ok2 = 0, true
				}
				if ok1 && ok2 {
					pr := &price{Input: in, Output: out, CacheRead: in, CacheWrite: in}
					// With no cache price listed, a cached token is taken to cost as much as any other.
					if v, ok := perMillion(p.Audio); ok {
						pr.AudioInput = v
						pr.AudioCacheRead = v
					}
					if v, ok := perMillion(p.AudioCache); ok {
						pr.AudioCacheRead = v
					}
					if v, ok := perMillion(p.Image); ok {
						pr.ImageInput = v
					}
					if v, ok := perMillion(p.AudioOutput); ok {
						pr.AudioOutput = v
					}
					if v, ok := perMillion(p.ImageOutput); ok {
						pr.ImageOutput = v
					}
					if v, ok := perMillion(p.Read); ok {
						pr.CacheRead = v
					}
					if v, ok := perMillion(p.Write); ok {
						pr.CacheWrite = v
					}
					if v, ok := perMillion(p.Write1h); ok {
						pr.CacheWrite1h = v
					} else {
						pr.CacheWrite1h = max(pr.CacheWrite, doubleUSD(pr.Input))
					}
					if p.WebSearch != "" {
						if v, err := parseUSD(p.WebSearch); err == nil {
							pr.WebSearch = v
						}
					}
					for _, ov := range p.Overrides {
						po := priceOverride{}
						if ov.MinPromptTokens != nil && *ov.MinPromptTokens >= 0 && *ov.MinPromptTokens <= 1e12 && *ov.MinPromptTokens == math.Trunc(*ov.MinPromptTokens) {
							n := int64(*ov.MinPromptTokens)
							po.MinPromptTokens = &n
						}
						if v, ok := perMillion(ov.Prompt); ok {
							po.Input = &v
						}
						if v, ok := perMillion(ov.Audio); ok {
							po.AudioInput = &v
						}
						if v, ok := perMillion(ov.AudioCache); ok {
							po.AudioCacheRead = &v
						}
						if v, ok := perMillion(ov.Completion); ok {
							po.Output = &v
						}
						if v, ok := perMillion(ov.Read); ok {
							po.CacheRead = &v
						}
						if v, ok := perMillion(ov.Write); ok {
							po.CacheWrite = &v
						}
						if v, ok := perMillion(ov.Write1h); ok {
							po.CacheWrite1h = &v
						}
						if po.Input != nil || po.AudioInput != nil || po.AudioCacheRead != nil || po.Output != nil || po.CacheRead != nil || po.CacheWrite != nil || po.CacheWrite1h != nil {
							pr.Overrides = append(pr.Overrides, po)
						}
					}
					l.price = pr
				}
			}
			models = append(models, l)
		}
		if !list.HasMore {
			return models, http.StatusOK, nil
		}
		if list.LastID == "" || seenCursors[list.LastID] {
			return nil, http.StatusOK, fmt.Errorf("the list of models was cut short at page %d", page+1)
		}
		seenCursors[list.LastID] = true
		afterID = list.LastID
	}
	return nil, http.StatusOK, fmt.Errorf("the list of models exceeded %d pages", maxModelPages)
}

// listGeminiModels fetches all pages of GET /v1beta/models from a Gemini backend.
// Only models supporting generateContent with safe model IDs are exposed.
func (s *server) listGeminiModels(ctx context.Context, b backend) ([]listed, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	type geminiModel struct {
		Name                       string   `json:"name"`
		OutputTokenLimit           int64    `json:"outputTokenLimit"`
		SupportedGenerationMethods []string `json:"supportedGenerationMethods"`
	}
	type geminiPage struct {
		Models        []json.RawMessage `json:"models"`
		NextPageToken string            `json:"nextPageToken"`
	}
	var models []listed
	seenTokens := map[string]bool{}
	pageToken := ""
	for page := range maxModelPages {
		u := b.BaseURL + "/v1beta/models?pageSize=1000"
		if pageToken != "" {
			u += "&pageToken=" + url.QueryEscape(pageToken)
		}
		req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
		if err != nil {
			return nil, err
		}
		if err := s.authorize(req.Header, b); err != nil {
			return nil, err
		}
		resp, err := s.client.Do(req)
		if err != nil {
			return nil, err
		}
		var lp geminiPage
		status := resp.StatusCode
		statusText := resp.Status
		var decodeErr error
		if status == 200 {
			decodeErr = json.NewDecoder(resp.Body).Decode(&lp)
		}
		resp.Body.Close()
		if status != 200 {
			return nil, fmt.Errorf("the list of models answered %s", statusText)
		}
		if decodeErr != nil {
			return nil, decodeErr
		}
		for _, raw := range lp.Models {
			var m geminiModel
			if err := json.Unmarshal(raw, &m); err != nil {
				return nil, err
			}
			id := strings.TrimPrefix(m.Name, "models/")
			if !validGeminiModelID(id) {
				continue
			}
			if len(m.SupportedGenerationMethods) > 0 && !contains(m.SupportedGenerationMethods, "generateContent") {
				continue
			}
			models = append(models, listed{
				ID:               id,
				outputTokenLimit: m.OutputTokenLimit,
				geminiRaw:        raw,
			})
		}
		if lp.NextPageToken == "" {
			return models, nil
		}
		if seenTokens[lp.NextPageToken] {
			return nil, fmt.Errorf("the list of models repeated page token at page %d", page+1)
		}
		seenTokens[lp.NextPageToken] = true
		pageToken = lp.NextPageToken
	}
	return nil, fmt.Errorf("the list of models exceeded %d pages", maxModelPages)
}

// validGeminiModelID reports whether id is a safe single path segment for /v1beta/models/{id}:action.
// It forbids slashes, percent signs, colons, query/fragment delimiters, whitespace, and dot-dot segments.
func validGeminiModelID(id string) bool {
	if id == "" || len(id) > 200 || strings.Contains(id, "..") {
		return false
	}
	for i := range len(id) {
		c := id[i]
		alnum := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
		punct := c == '.' || c == '-' || c == '_'
		if !alnum && !punct {
			return false
		}
		if (i == 0 || i == len(id)-1) && !alnum {
			return false
		}
	}
	return true
}

// perMillion turns a price for one token into a price for a million.
func perMillion(perToken string) (usd, bool) {
	r, ok := new(big.Rat).SetString(perToken)
	if !ok || r.Sign() < 0 {
		return 0, false
	}
	u, err := ceil(r.Mul(r, big.NewRat(1_000_000*nanoPerDollar, 1)))
	return u, err == nil
}

// lastKnown is what to use while the backend does not answer.
func (l modelList) lastKnown() ([]listed, error) {
	if l.at.IsZero() {
		return nil, l.err
	}
	return l.models, nil
}

// modelsOf returns the backend's models, asking again when the list is older than maxAge. When the
// backend does not answer, the last list is used, and it is not asked again until listRetry has passed.
func (s *server) modelsOf(ctx context.Context, b backend, maxAge time.Duration) ([]listed, error) {
	s.mu.Lock()
	have, ok := s.lists[b.Name]
	s.mu.Unlock()
	if ok && s.now().Sub(have.at) < maxAge {
		return have.models, nil
	}
	if have.err != nil && s.now().Sub(have.failedAt) < listRetry {
		return have.lastKnown()
	}
	// Every caller shares the result, so one that hangs up must not make the backend look down.
	models, err := s.listModels(context.WithoutCancel(ctx), b)
	if err != nil {
		s.log.Warn("cannot list models", "backend", b.Name, "error", err)
		s.mu.Lock()
		defer s.mu.Unlock()
		have = s.lists[b.Name]
		have.failedAt, have.err = s.now(), err
		s.lists[b.Name] = have
		return have.lastKnown()
	}
	s.mu.Lock()
	s.lists[b.Name] = modelList{models: models, at: s.now()}
	s.mu.Unlock()
	return models, nil
}

// route is where a call goes.
type route struct {
	backend          backend
	model            string // the backend's name for it
	price            price
	source           string // where the price is from
	backendHasPrices bool   // true when the backend's model list carries prices (such as OpenRouter)
	outputTokenLimit int64  // model's own output limit when listed by the backend (Gemini)
	listing          listed // what the backend's list says of the model
	primary          bool   // where the call goes when nothing is wrong
}

// find matches a name with the backend's models. An exact match wins over a shared common name.
func find(models []listed, name string) (listed, bool, error) {
	var same []listed
	for _, m := range models {
		if m.ID == name {
			return m, true, nil
		}
		if commonName(m.ID) == commonName(name) {
			same = append(same, m)
		}
	}
	if len(same) > 1 {
		return listed{}, false, refusal{400, "invalid_request_error", fmt.Sprintf("%q could be %s or %s. Use the full name.", name, same[0].ID, same[1].ID)}
	}
	if len(same) == 0 {
		return listed{}, false, nil
	}
	return same[0], true, nil
}

// stripDate removes a trailing -YYYYMMDD snapshot suffix from a model name, if present.
func stripDate(id string) string {
	if len(id) <= 9 || id[len(id)-9] != '-' {
		return id
	}
	for _, c := range id[len(id)-8:] {
		if c < '0' || c > '9' {
			return id
		}
	}
	return id[:len(id)-9]
}

// sameModel reports whether two model IDs refer to the same model (allowing maker prefix, dot/hyphen,
// and -YYYYMMDD snapshot differences).
func sameModel(a, b string) bool {
	return a == b || commonName(a) == commonName(b) || commonName(stripDate(a)) == commonName(stripDate(b))
}

func listHasPrices(models []listed) bool {
	return slices.ContainsFunc(models, func(m listed) bool { return m.price != nil })
}

// routeTo builds the route to a listed model using the highest-priority price on b itself.
func (b backend) routeTo(m listed) route {
	r := route{backend: b, model: m.ID, price: *b.Estimate, source: costBackend, outputTokenLimit: m.outputTokenLimit, listing: m}
	if m.price != nil {
		r.price, r.source = *m.price, costListed
	}
	if p, ok := b.Prices[m.ID]; ok {
		r.price, r.source = p, costSet
	} else if p, ok := b.Prices["models/"+m.ID]; ok {
		r.price, r.source = p, costSet
	}
	return r
}

// resolveRoute builds the route to m on b, falling back to another backend's listed price (such as
// OpenRouter's) before b's blanket estimate. A free price on another backend is never inherited.
func (s *server) resolveRoute(ctx context.Context, all []backend, b backend, models []listed, m listed) route {
	r := b.routeTo(m)
	r.backendHasPrices = listHasPrices(models)
	if r.source != costBackend {
		return r
	}
	if p, ok := s.otherBackendPrice(ctx, all, b.Name, m.ID); ok {
		r.price, r.source = p, costOther
	}
	return r
}

func (s *server) otherBackendPrice(ctx context.Context, all []backend, skipBackend, modelID string) (price, bool) {
	names := []string{modelID}
	if base := stripDate(modelID); base != modelID {
		names = append(names, base)
	}
	for _, other := range all {
		if other.Name == skipBackend {
			continue
		}
		otherModels, err := s.modelsOf(ctx, other, time.Hour)
		if err != nil {
			continue
		}
		for _, name := range names {
			om, ok, err := find(otherModels, name)
			if err == nil && ok && om.price != nil && !om.price.free() {
				return *om.price, true
			}
		}
	}
	return price{}, false
}

// priceForModel returns the price and cost source for a model that actually ran an iteration or answered
// a call. When a backend that does not report costs answers with a model not found in any price source,
// it falls back to the backend's estimate rather than the requested model's price.
func (s *server) priceForModel(ctx context.Context, to route, modelID string) (price, string) {
	if modelID == "" || sameModel(modelID, to.model) {
		return to.price, to.source
	}
	b := to.backend
	if p, ok := b.Prices[modelID]; ok {
		return p, costSet
	}
	if p, ok := b.Prices["models/"+modelID]; ok {
		return p, costSet
	}
	if models, err := s.modelsOf(ctx, b, time.Hour); err == nil {
		for _, name := range []string{modelID, stripDate(modelID)} {
			if m, ok, err := find(models, name); err == nil && ok {
				if p, ok := b.Prices[m.ID]; ok {
					return p, costSet
				}
				if p, ok := b.Prices["models/"+m.ID]; ok {
					return p, costSet
				}
				if m.price != nil {
					return *m.price, costListed
				}
			}
		}
	}
	if all, err := s.store.backends(ctx); err == nil {
		if p, ok := s.otherBackendPrice(ctx, all, b.Name, modelID); ok {
			return p, costOther
		}
	}
	if !to.backendHasPrices {
		return *b.Estimate, costBackend
	}
	return to.price, to.source
}

func (s *server) route(ctx context.Context, k key, format, asked string) (route, error) {
	all, err := s.store.backends(ctx)
	if err != nil {
		return route{}, err
	}
	backends := all
	name := asked
	if first, rest, ok := strings.Cut(asked, "/"); ok {
		if i := slices.IndexFunc(backends, func(b backend) bool { return b.Name == first }); i >= 0 {
			backends, name = backends[i:i+1], rest
		}
	}
	var unreachable []string
	// An hour-old list is good enough for a model it has. A model it lacks may have come out since.
	for _, age := range []time.Duration{time.Hour, time.Minute} {
		unreachable = nil
		for _, b := range backends {
			if !contains(b.Formats, format) || (len(k.Backends) > 0 && !contains(k.Backends, b.Name)) {
				continue
			}
			models, err := s.modelsOf(ctx, b, age)
			if err != nil {
				unreachable = append(unreachable, b.Name)
				continue
			}
			m, ok, err := find(models, name)
			if err != nil {
				return route{}, err
			}
			if !ok {
				continue
			}
			if !k.allows(m.ID) {
				return route{}, refusal{403, "permission_error", fmt.Sprintf("This key may not use %s. It may use %s.", asked, strings.Join(k.Models, ", "))}
			}
			return s.resolveRoute(ctx, all, b, models, m), nil
		}
	}
	if len(unreachable) > 0 {
		return route{}, refusal{502, "api_error", "Cannot read the models of " + strings.Join(unreachable, ", ") + "."}
	}
	return route{}, refusal{404, "not_found_error", fmt.Sprintf("No backend this key may use has %s in the %s format.", asked, format)}
}

// allows reports whether the key may use a model. A pattern such as claude-* is matched with the common
// name. One that names a maker, such as openai/*, is matched with the backend's whole name, so that it
// does not allow another maker's models.
func (k key) allows(id string) bool {
	return len(k.Models) == 0 || slices.ContainsFunc(k.Models, func(p string) bool {
		name := commonName(id)
		if strings.Contains(p, "/") {
			name = spelling(id)
		}
		ok, _ := path.Match(spelling(p), name)
		return ok
	})
}
