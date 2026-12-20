package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math/big"
	"net/http"
	"path"
	"slices"
	"strings"
	"time"
)

// listed is a model a backend says it has.
type listed struct {
	ID    string
	price *price // nil when the list gives none
}

type modelList struct {
	models []listed
	at     time.Time
}

// commonName is the name that different spellings of a model share: no maker, and hyphens for dots.
// anthropic/claude-opus-5.5 and claude-opus-5-5 are both claude-opus-5-5.
func commonName(id string) string { return spelling(id[strings.LastIndex(id, "/")+1:]) }

func spelling(id string) string { return strings.ReplaceAll(strings.ToLower(id), ".", "-") }

// listModels asks the backend for its models. The path is the same for every format it speaks.
func (s *server) listModels(ctx context.Context, b backend) ([]listed, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", b.BaseURL+"/v1/models", nil)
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
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("the list of models answered %s", resp.Status)
	}
	var list struct {
		Data []struct {
			ID      string `json:"id"`
			Pricing *struct {
				Prompt     string `json:"prompt"`
				Completion string `json:"completion"`
				Read       string `json:"input_cache_read"`
				Write      string `json:"input_cache_write"`
			} `json:"pricing"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		return nil, err
	}
	var models []listed
	for _, m := range list.Data {
		l := listed{ID: m.ID}
		if p := m.Pricing; p != nil {
			in, ok1 := perMillion(p.Prompt)
			out, ok2 := perMillion(p.Completion)
			if ok1 && ok2 {
				l.price = &price{Input: in, Output: out, CacheRead: in, CacheWrite: in}
				// With no cache price listed, a cached token is taken to cost as much as any other.
				if v, ok := perMillion(p.Read); ok {
					l.price.CacheRead = v
				}
				if v, ok := perMillion(p.Write); ok {
					l.price.CacheWrite = v
				}
			}
		}
		models = append(models, l)
	}
	return models, nil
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

// modelsOf returns the backend's models, asking again when the list is older than maxAge. When the
// backend does not answer, the last list is used.
func (s *server) modelsOf(ctx context.Context, b backend, maxAge time.Duration) ([]listed, error) {
	s.mu.Lock()
	have, ok := s.lists[b.Name]
	s.mu.Unlock()
	if ok && s.now().Sub(have.at) < maxAge {
		return have.models, nil
	}
	models, err := s.listModels(ctx, b)
	if err != nil {
		s.log.Warn("cannot list models", "backend", b.Name, "error", err)
		if ok {
			return have.models, nil
		}
		return nil, err
	}
	s.mu.Lock()
	s.lists[b.Name] = modelList{models, s.now()}
	s.mu.Unlock()
	return models, nil
}

// route is where a call goes.
type route struct {
	backend backend
	model   string // the backend's name for it
	price   price
	source  string // where the price is from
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

// routeTo builds the route to a listed model using the highest-priority price available.
func (b backend) routeTo(m listed) route {
	r := route{b, m.ID, *b.Estimate, costBackend}
	if m.price != nil {
		r.price, r.source = *m.price, costListed
	}
	if p, ok := b.Prices[m.ID]; ok {
		r.price, r.source = p, costSet
	}
	return r
}

func (s *server) route(ctx context.Context, k key, format, asked string) (route, error) {
	backends, err := s.store.backends(ctx)
	if err != nil {
		return route{}, err
	}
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
			return b.routeTo(m), nil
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
