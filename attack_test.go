package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// The tests of this file attack the limits of a key: with backends that lie or break, with calls that end in
// every way at once, and with changes to the key and the end of the process in the middle of a call.

// biller is a backend that answers in every way a backend can, and adds up what an honest one bills.
type biller struct {
	mu      sync.Mutex
	rng     *rand.Rand
	billed  map[string]int64 // the caller named in the request -> tokens
	running map[string]int
	most    map[string]int // the most calls of a caller that ran at once
}

func (b *biller) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	var q struct {
		MaxTokens int64 `json:"max_tokens"`
		Metadata  struct {
			UserID string `json:"user_id"`
		} `json:"metadata"`
	}
	json.Unmarshal(body, &q)
	who := q.Metadata.UserID
	b.mu.Lock()
	in, out := 1+b.rng.Int64N(int64(len(body))), 1+b.rng.Int64N(q.MaxTokens)
	way := b.rng.IntN(8)
	if way == 0 {
		in, out = 0, 0
	}
	b.billed[who] += in + out
	b.running[who]++
	b.most[who] = max(b.most[who], b.running[who])
	pause := time.Duration(b.rng.IntN(20)) * time.Millisecond
	b.mu.Unlock()
	time.Sleep(pause)
	// The gateway sees the end of the answer only after this, so it never counts fewer running calls than here.
	b.mu.Lock()
	b.running[who]--
	b.mu.Unlock()

	usage := fmt.Sprintf(`"usage":{"input_tokens":%d,"output_tokens":%d}`, in, out)
	stream := func(last string) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"type\":\"message_start\",\"message\":{\"model\":\"claude-opus-5.5\",\"usage\":{\"input_tokens\":%d,\"output_tokens\":1}}}\n\n", in)
		w.(http.Flusher).Flush()
		io.WriteString(w, last)
	}
	switch way {
	case 0: // refused before any work
		w.WriteHeader(503)
	case 1: // failed after the work
		w.WriteHeader(500)
	case 2: // failed after the work, and says so
		w.WriteHeader(529)
		io.WriteString(w, `{`+usage+`}`)
	case 3: // no usage
		io.WriteString(w, `{"model":"claude-opus-5.5"}`)
	case 4: // broken off
		stream("")
		panic(http.ErrAbortHandler)
	case 5: // ended too early
		stream("")
	case 6:
		stream(fmt.Sprintf("data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":%d}}\n\ndata: {\"type\":\"message_stop\"}\n\n", out))
	default:
		io.WriteString(w, `{"model":"claude-opus-5.5",`+usage+`}`)
	}
}

func TestNoMixOfCallsTakesAKeyPastItsLimits(t *testing.T) {
	b := &biller{rng: rand.New(rand.NewPCG(31, 0)), billed: map[string]int64{}, running: map[string]int{}, most: map[string]int{}}
	x := start(t, b.ServeHTTP)
	spare := newFallbackBackend(t, testModels, func(w http.ResponseWriter, r *http.Request, body []byte) {
		r.Body = io.NopCloser(bytes.NewReader(body))
		b.ServeHTTP(w, r)
	})
	putOpenRouterBackend(x, spare.server.URL, `{"input":10,"output":50}`, 5)
	x.addRules("rules few { max-in-flight 2 }")
	const inFlight, callers, each = 2, 4, 60
	// The first run out, and the last has room, so that its calls always overlap.
	limitTokens := [callers]int64{4_000, 6_000, 8_000, 1_000_000}
	secrets, ids := make([]string, callers), make([]int64, callers)
	for i := range secrets {
		secrets[i] = x.key(fmt.Sprintf(`{"name":"caller-%d","limits":[{"period":"total","usd":50,"tokens":%d}],"rules":"few"}`, i, limitTokens[i]))
		ids[i] = tokKeyID(t, x, secrets[i])
	}
	ctx := context.Background()
	recorded := func(i int) (n int64) {
		if err := x.s.store.db.QueryRow(ctx, "SELECT coalesce(sum(tokens), 0)::bigint FROM calls WHERE key_id = $1", ids[i]).Scan(&n); err != nil {
			t.Error(err)
		}
		return n
	}
	var wg sync.WaitGroup
	var refused atomic.Int64
	for i := range callers {
		for part := range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				rng := rand.New(rand.NewPCG(uint64(i), uint64(part)))
				for range each / 4 {
					call, hangUp := context.WithCancel(ctx)
					body := fmt.Sprintf(`{"model":"claude-opus-5-5","max_tokens":%d,"metadata":{"user_id":"%d"},"messages":[{"role":"user","content":"hi"}]}`, 1+rng.IntN(900), i)
					req, _ := http.NewRequestWithContext(call, "POST", x.url+pathMessages, strings.NewReader(body))
					req.Header.Set("X-Api-Key", secrets[i])
					if rng.IntN(3) == 0 {
						time.AfterFunc(time.Duration(rng.IntN(6))*time.Millisecond, hangUp)
					}
					if resp, err := http.DefaultClient.Do(req); err == nil {
						io.Copy(io.Discard, resp.Body)
						resp.Body.Close()
						if resp.StatusCode == 402 {
							refused.Add(1)
						}
					}
					hangUp()
					x.s.clearCooldown("fake")
					if n := recorded(i); n > limitTokens[i] {
						t.Errorf("caller %d has %d tokens held and used, and its limit is %d", i, n, limitTokens[i])
					}
				}
			}()
		}
	}
	wg.Wait()
	x.s.running.Wait()
	for i := range callers {
		who := fmt.Sprint(i)
		if n := recorded(i); b.billed[who] > n {
			t.Errorf("caller %d was billed for %d tokens, and %d are recorded", i, b.billed[who], n)
		}
		if b.most[who] > inFlight {
			t.Errorf("caller %d had %d calls running at once, and may have %d", i, b.most[who], inFlight)
		}
	}
	// Without these, the test would not have reached a limit or the second backend.
	if refused.Load() == 0 || len(spare.recorded()) == 0 {
		t.Errorf("%d calls were refused and %d reached the second backend, want some of each", refused.Load(), len(spare.recorded()))
	}
}

func TestAChangeToAKeyInTheMiddleOfACallStopsItsNextAttempt(t *testing.T) {
	for _, c := range []struct {
		what, method, path, body string
		want                     int
	}{
		{"it is revoked", "DELETE", "/api/keys/%d", "", 401},
		{"its limit is lowered", "PUT", "/api/keys/%d/limits", `[{"period":"total","usd":0.000001}]`, 503},
	} {
		t.Run(c.what, func(t *testing.T) {
			var x *setup
			var id int64
			x = start(t, func(w http.ResponseWriter, r *http.Request) {
				x.admin(c.method, fmt.Sprintf(c.path, id), c.body, 200)
				w.WriteHeader(503)
			})
			spare := newFallbackBackend(t, testModels, answersOpus)
			putOpenRouterBackend(x, spare.server.URL, `{"input":10,"output":50}`, 5)
			k := x.key(roomy)
			id = tokKeyID(t, x, k)
			if resp, b := x.do("POST", pathMessages, k, opus); resp.StatusCode != c.want || len(spare.recorded()) != 0 {
				t.Errorf("got %d %s after %d calls to the second backend, want %d and none", resp.StatusCode, b, len(spare.recorded()), c.want)
			}
		})
	}
}

// TestGatewayProcess is the program itself when another test runs it as a process of its own.
func TestGatewayProcess(t *testing.T) {
	if os.Getenv("IC_TEST_PROCESS") == "" {
		t.Skip("only for TestACallThatDiesWithTheGatewayKeepsCounting")
	}
	if err := run(nil, io.Discard, slog.New(slog.NewJSONHandler(io.Discard, nil))); err != nil {
		t.Fatal(err)
	}
}

func TestACallThatDiesWithTheGatewayKeepsCounting(t *testing.T) {
	arrived, release := make(chan struct{}), make(chan struct{})
	x := start(t, func(w http.ResponseWriter, r *http.Request) {
		arrived <- struct{}{}
		<-release
	})
	defer close(release)
	// Room for one call, which holds about 190 tokens.
	k := x.key(`{"name":"tight","limits":[{"period":"total","tokens":200}]}`)
	var schema string
	if err := x.s.store.db.QueryRow(context.Background(), "SELECT current_schema()").Scan(&schema); err != nil {
		t.Fatal(err)
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := l.Addr().String()
	l.Close()
	join := "?"
	if strings.Contains(os.Getenv("IC_TEST_DATABASE_URL"), "?") {
		join = "&"
	}
	gateway := exec.Command(os.Args[0], "-test.run=^TestGatewayProcess$")
	gateway.Env = append(os.Environ(), "IC_TEST_PROCESS=1", "IC_LISTEN="+addr, "IC_ADMIN_TOKEN="+testAdmin, "IC_CREDENTIAL_FAKE=backend-secret", "IC_SENTRY_DSN=",
		"IC_DATABASE_URL="+os.Getenv("IC_TEST_DATABASE_URL")+join+"search_path="+schema)
	if err := gateway.Start(); err != nil {
		t.Fatal(err)
	}
	defer gateway.Wait()
	defer gateway.Process.Kill()
	for deadline := time.Now().Add(30 * time.Second); ; time.Sleep(20 * time.Millisecond) {
		if resp, err := http.Get("http://" + addr + "/healthz"); err == nil {
			resp.Body.Close()
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the gateway did not start")
		}
	}
	go func() {
		req, _ := http.NewRequest("POST", "http://"+addr+pathMessages, strings.NewReader(opus))
		req.Header.Set("X-Api-Key", k)
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
		}
	}()
	select {
	case <-arrived:
	case <-time.After(30 * time.Second):
		t.Fatal("the call did not reach the backend")
	}
	gateway.Process.Kill() // no time to record anything
	gateway.Wait()

	// The gateway of the test stands for the one that starts again: it has the same database and no memory of the call.
	if resp, b := x.do("POST", pathMessages, k, opus); resp.StatusCode != 402 {
		t.Errorf("after the gateway was killed in a call: got %d %s, want 402", resp.StatusCode, b)
	}
}
