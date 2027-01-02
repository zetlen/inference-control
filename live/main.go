// Live sends a few small calls through a running gateway to real backends, and checks that what each one cost
// was held for it. A fake backend cannot show how a real one reads a request or reports its use. It spends
// money, so without --spend it only lists the calls.
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/spf13/pflag"
)

const (
	short, long = 64, 400 // the most output tokens of a call that sets them
	count       = "Count from 1 to 300, one number on each line. Write nothing else."
)

// probe is one call. A backend may refuse one that is odd.
type probe struct {
	name, path, body string
	max              int64 // the most output tokens that the body allows, when the check is to compare them
	odd              bool
	hangUp           bool
	search           bool
}

// probes are the calls for one format, to a model that is given by its common name.
func probes(format, model string) []probe {
	path := map[string]string{"anthropic": "/v1/messages", "responses": "/v1/responses", "chat": "/v1/chat/completions"}[format]
	field := map[string]string{"anthropic": "max_tokens", "responses": "max_output_tokens", "chat": "max_completion_tokens"}[format]
	stream := path
	body := func(prompt, limit, more string) string {
		if format == "responses" {
			return fmt.Sprintf(`{"model":%q,"input":%q%s%s}`, model, prompt, limit, more)
		}
		return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}]%s%s}`, model, prompt, limit, more)
	}
	most := func(n int) string { return fmt.Sprintf(`,%q:%d`, field, n) }
	streamed, search := `,"stream":true`, ""
	switch format {
	case "anthropic":
		search = `,"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":1}]`
	case "responses":
		search = `,"tools":[{"type":"web_search"}],"max_tool_calls":1`
	case "chat":
		streamed = `,"stream":true,"stream_options":{"include_usage":true}`
	case "gemini":
		path, stream = "/v1beta/models/"+model+":generateContent", "/v1beta/models/"+model+":streamGenerateContent?alt=sse"
		field, streamed, search = "maxOutputTokens", "", `,"tools":[{"googleSearch":{}}]`
		body = func(prompt, limit, more string) string {
			return fmt.Sprintf(`{"contents":[{"role":"user","parts":[{"text":%q}]}],"generationConfig":{%s}%s}`, prompt, strings.TrimPrefix(limit, ","), more)
		}
	default:
		return nil
	}
	// The same name and number as in the plain call, in a spelling that a reader could take for another.
	odd := fmt.Sprintf(`,"%s\u%04x%s":%d.0e0`, field[:3], field[3], field[4:], short)
	all := []probe{
		{name: "plain", path: path, body: body(count, most(short), ""), max: short},
		{name: "streamed", path: stream, body: body(count, most(short), streamed), max: short},
		{name: "caller hangs up", path: stream, body: body(count, most(long), streamed), max: long, hangUp: true},
		{name: "limit in an odd spelling", path: path, body: body(count, odd, ""), max: short, odd: true},
	}
	if format != "anthropic" { // which refuses a call that sets no limit
		all = append(all, probe{name: "no limit on the answer", path: path, body: body("Say hi.", "", "")})
	}
	if search != "" {
		all = append(all, probe{name: "web search", path: path, body: body("Search the web once for the newest release of Go and name it.", most(long), search), search: true})
	}
	return all
}

type gateway struct{ url, admin string }

// send makes a request and decodes an answer of the gateway's own into out.
func (g gateway) send(method, path, token, body string, out any) error {
	req, err := http.NewRequest(method, g.url+path, strings.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode >= 300 {
		return fmt.Errorf("%s %s: %d %s", method, path, resp.StatusCode, b)
	}
	return json.Unmarshal(b, out)
}

// left is what the key can still spend.
func (g gateway) left(secret string) (float64, error) {
	var k struct {
		Remaining json.Number `json:"remaining_usd"`
	}
	if err := g.send("GET", "/v1/key", secret, "", &k); err != nil {
		return 0, err
	}
	return k.Remaining.Float64()
}

// try makes one call. It returns what the call used, a problem, and a reason why the call showed nothing.
func (g gateway) try(p probe, secret string) (line, problem, unchecked string) {
	fail := func(format string, a ...any) (string, string, string) {
		return line, fmt.Sprintf(format, a...), ""
	}
	before, err := g.left(secret)
	if err != nil {
		return fail("%v", err)
	}
	req, err := http.NewRequest("POST", g.url+p.path, strings.NewReader(p.body))
	if err != nil {
		return fail("%v", err)
	}
	req.Header.Set("Authorization", "Bearer "+secret)
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fail("%v", err)
	}
	id := resp.Header.Get("X-Inference-Control-Call")
	var said []byte
	if p.hangUp && id != "" {
		said = make([]byte, 1)
		_, err = io.ReadFull(resp.Body, said)
	} else {
		said, err = io.ReadAll(resp.Body)
	}
	resp.Body.Close()
	said = bytes.TrimSpace(said[:min(len(said), 300)])
	if id == "" {
		if resp.StatusCode == http.StatusPaymentRequired {
			return line, "", fmt.Sprintf("the money left does not cover what the call holds: %s", said)
		}
		return fail("the gateway refused it: %d %s", resp.StatusCode, said)
	}
	if err != nil {
		return fail("the answer broke off: %v", err)
	}
	after, err := json.Number(resp.Header.Get("X-Inference-Control-Remaining-USD")).Float64()
	if err != nil {
		return fail("the answer does not say what the key has left: %v", err)
	}
	held := before - after

	var c struct {
		Cost     json.Number `json:"cost_usd"`
		Source   string      `json:"cost_source"`
		Tokens   int64       `json:"tokens"`
		Output   int64       `json:"output_tokens"`
		Searches int64       `json:"web_searches"`
	}
	// The gateway reads the answer of a caller that hung up to its end, and then records it.
	for deadline := time.Now().Add(2 * time.Minute); ; time.Sleep(200 * time.Millisecond) {
		if err = g.send("GET", "/v1/calls/"+id, secret, "", &c); err == nil {
			break
		}
		if time.Now().After(deadline) {
			return fail("call %s has no record: %v", id, err)
		}
	}
	cost, err := c.Cost.Float64()
	if err != nil {
		return fail("call %s has the cost %q", id, c.Cost)
	}
	line = fmt.Sprintf("held $%.6f, cost $%.6f (%s), %d tokens, %d of them output", held, cost, c.Source, c.Tokens, c.Output)
	switch {
	case resp.StatusCode >= 300 && p.odd && resp.StatusCode < 500:
		return line, "", fmt.Sprintf("the backend refused it: %d %s", resp.StatusCode, said)
	case resp.StatusCode >= 300:
		return fail("the backend answered %d %s", resp.StatusCode, said)
	case c.Source == "held":
		return fail("the gateway could not read the use from the answer")
	case c.Tokens == 0:
		return fail("the call was recorded with no use")
	case p.max > 0 && c.Output > p.max:
		return fail("the backend wrote more than the %d tokens that the gateway read as the limit", p.max)
	case cost > held+1e-9 && p.search:
		line += "; past its hold, as the README says a search can be"
	case cost > held+1e-9:
		return fail("the call cost more than was held for it")
	}
	if p.search && c.Searches == 0 {
		return line, "", "the model did not search, or the backend did not say so"
	}
	return line, "", ""
}

func run(args []string, out io.Writer) error {
	// pflag reads a long option only with two dashes, so that it cannot be mistaken for a cluster of short ones.
	flags := pflag.NewFlagSet("live", pflag.ContinueOnError)
	flags.SetOutput(out)
	address := flags.String("url", "http://127.0.0.1:8080", "the address of the gateway")
	spend := flags.Float64("spend", 0, "the most dollars to spend; without it, the calls are listed and none is made")
	only := flags.String("backend", "", "use only this backend")
	if err := flags.Parse(args); err != nil {
		return err
	}
	g := gateway{strings.TrimRight(*address, "/"), os.Getenv("IC_ADMIN_TOKEN")}
	if g.admin == "" {
		return fmt.Errorf("IC_ADMIN_TOKEN is not set to the gateway's admin token")
	}
	var have struct {
		Backends []struct {
			Name        string            `json:"name"`
			Formats     []string          `json:"formats"`
			CheckModels map[string]string `json:"check_models"`
		} `json:"backends"`
	}
	if err := g.send("GET", "/api/backends", g.admin, "", &have); err != nil {
		return err
	}
	var total float64
	passed, failed, unchecked := 0, 0, 0
	for _, b := range have.Backends {
		if *only != "" && b.Name != *only {
			continue
		}
		var secret string
		limit, before := max(*spend-total, 0), total
		if *spend > 0 {
			var k struct {
				ID     int64  `json:"id"`
				Secret string `json:"secret"`
			}
			// The key can use one backend, so a call that fails there does not move to another.
			body := fmt.Sprintf(`{"name":"live suite","limits":[{"period":"total","usd":%.6f}],"backends":[%q],"expires_at":%q}`,
				limit, b.Name, time.Now().Add(time.Hour).UTC().Format(time.RFC3339))
			if err := g.send("POST", "/api/keys", g.admin, body, &k); err != nil {
				return err
			}
			defer g.send("DELETE", fmt.Sprintf("/api/keys/%d", k.ID), g.admin, "", new(any))
			secret = k.Secret
		}
		slices.Sort(b.Formats)
		for _, format := range b.Formats {
			model := strings.TrimPrefix(b.CheckModels[format], b.Name+"/")
			for _, p := range probes(format, model) {
				what := fmt.Sprintf("%s, %s, %s: %s", b.Name, format, model, p.name)
				if *spend <= 0 {
					fmt.Fprintln(out, what)
					continue
				}
				line, problem, why := g.try(p, secret)
				switch {
				case problem != "":
					failed++
					fmt.Fprintf(out, "FAIL        %s: %s. %s\n", what, problem, line)
				case why != "":
					unchecked++
					fmt.Fprintf(out, "NOT CHECKED %s: %s. %s\n", what, why, line)
				default:
					passed++
					fmt.Fprintf(out, "ok          %s: %s\n", what, line)
				}
				// What the key has left also counts a call that has no record.
				left, err := g.left(secret)
				if err != nil {
					return err
				}
				if total = before + limit - left; total > *spend {
					return fmt.Errorf("stopped, because the calls cost $%.6f and the most to spend is $%.6f", total, *spend)
				}
			}
		}
	}
	if *spend <= 0 {
		fmt.Fprintln(out, "No call was made. Pass --spend with the most dollars to spend to make them.")
		return nil
	}
	fmt.Fprintf(out, "%d passed, %d failed, %d not checked. The gateway counted $%.6f. Compare it with what each backend bills.\n", passed, failed, unchecked, total)
	if failed > 0 || passed == 0 {
		return fmt.Errorf("the live suite failed")
	}
	return nil
}

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "live:", err)
		os.Exit(1)
	}
}
