package main

import (
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// callAs makes a call and checks its status and its Retry-After header, once the call is recorded.
func (x *setup) callAs(when, k, body string, status int, retryAfter string) string {
	x.t.Helper()
	resp, b := x.do("POST", "/v1/messages", k, body)
	x.s.running.Wait()
	if resp.StatusCode != status || resp.Header.Get("Retry-After") != retryAfter {
		x.t.Fatalf("%s: got %d with Retry-After %q, want %d with %q: %s", when, resp.StatusCode, resp.Header.Get("Retry-After"), status, retryAfter, b)
	}
	return b
}

func TestALimitOnCallsCountsTheLastSixtySeconds(t *testing.T) {
	x := start(t, answer)
	k := x.key(`{"name":"rpm","limits":[{"period":"day","usd":9},{"period":"minute","calls":2}]}`)
	x.callAs("the first call", k, opus, 200, "")
	x.pass(50 * time.Second)
	x.callAs("the second call", k, opus, 200, "")
	if b := x.callAs("a third call within the minute", k, opus, 429, "11"); !strings.Contains(b, `"rate_limit_error"`) {
		t.Errorf("the refusal is %s", b)
	}
	if _, b := x.do("GET", "/v1/key", k, ""); !strings.Contains(b, `{"period":"minute","calls":2,"spent_calls":2,"remaining_calls":0}`) {
		t.Errorf("the key's status is %s", b)
	}
	x.pass(11 * time.Second)
	x.callAs("as long after as the refusal said", k, opus, 200, "")
	if m := x.admin("GET", "/metrics", "", 200); !strings.Contains(m, `inference_control_refusals_total{key="rpm",reason="rate_limit"} 1`) {
		t.Errorf("the metrics are %s", m)
	}
}

func TestALongCallCountsAsACallOnlyWhenItBegins(t *testing.T) {
	var x *setup
	x = start(t, func(w http.ResponseWriter, r *http.Request) {
		x.pass(90 * time.Second) // how long each call takes
		answer(w, r)
	})
	k := x.key(`{"name":"rpm","limits":[{"period":"day","usd":9},{"period":"minute","calls":1}]}`)
	x.callAs("the first call", k, opus, 200, "")
	x.callAs("a call right after it, 90 seconds after it began", k, opus, 200, "")
}

func TestALimitOnCallsForADaySaysWhenItResets(t *testing.T) {
	x := start(t, answer)
	k := x.key(`{"name":"rpd","limits":[{"period":"day","usd":9,"calls":1}]}`)
	x.callAs("the first call", k, opus, 200, "")
	x.callAs("the second call at noon", k, opus, 429, fmt.Sprint(12*60*60+1))
	once := x.key(`{"name":"once","limits":[{"period":"total","usd":9,"calls":1}]}`)
	x.callAs("the only call", once, opus, 200, "")
	x.callAs("another call, for which there is never room", once, opus, 402, "")
}

func TestALimitOnTokensInAMinuteCountsWhatIsHeld(t *testing.T) {
	x := start(t, answer)
	// A call holds about 190 tokens and uses 1,130, which takes up the room for the next one.
	k := x.key(`{"name":"tpm","limits":[{"period":"day","usd":9},{"period":"minute","tokens":1200}]}`)
	x.callAs("the first call", k, opus, 200, "")
	x.pass(20 * time.Second)
	x.callAs("a call that has no room yet", k, opus, 429, "41")
	long := strings.Replace(opus, "100", "2000", 1)
	if b := x.callAs("a call that is larger than the limit", k, long, 402, ""); !strings.Contains(b, "never fit") {
		t.Errorf("the refusal does not say that the call can never fit: %s", b)
	}
	x.pass(41 * time.Second)
	x.callAs("after the first call has left the minute", k, opus, 200, "")
}

func TestACallThatNeverEndedDoesNotTakeUpRoomForever(t *testing.T) {
	x := start(t, answer)
	x.addRules("rules single { max-in-flight 1 }")
	k := x.key(`{"name":"lost","limits":[{"period":"day","usd":9}],"rules":"single"}`)
	// As the gateway leaves it when it stops in the middle of a call.
	id := tokKeyID(t, x, k)
	if _, _, err := x.s.store.hold(t.Context(), call{KeyID: &id, Tokens: 1}, x.now()); err != nil {
		t.Fatal(err)
	}
	x.pass(maxCall)
	x.callAs("while the lost call could still run", k, opus, 429, "6")
	x.pass(2 * time.Minute)
	x.callAs("after no call could still run", k, opus, 200, "")
}

func TestAMinuteOfTokensDoesNotBoundAFreeModel(t *testing.T) {
	x := newCleanGateway(t)
	free := newFallbackBackend(t, opusOnly, answersOpus)
	putAnthropicBackend(x, "free", free.server.URL, "x-api-key", `{}`, 0)
	x.callAs("a key with no budget in tokens", x.key(`{"name":"rate","limits":[{"period":"day","usd":9},{"period":"minute","tokens":9000}]}`), opus, 403, "")
	x.callAs("a key with one", x.key(`{"name":"budget","limits":[{"period":"day","tokens":9000}]}`), opus, 200, "")
}

func TestFallbackCountsEveryAttemptAsACall(t *testing.T) {
	const overloaded = `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`
	var down atomic.Bool
	x := newCleanGateway(t)
	first := newFailingBackend(t, opusOnly, &down, 529, overloaded)
	second := newFallbackBackend(t, opusOnly, answersOpus)
	putAnthropicBackend(x, "anthropic", first.server.URL, "x-api-key", paidPrice, 0)
	putOpenRouterBackend(x, second.server.URL, paidPrice, 1)
	down.Store(true)
	// The caller learns of the outage. The gateway's own limit was only met by its second attempt.
	one := x.key(`{"name":"one","limits":[{"period":"day","usd":9},{"period":"minute","calls":1}]}`)
	if b := x.callAs("room for one attempt", one, opus, 529, "5"); b != overloaded {
		t.Errorf("the caller got %s, want the first backend's own error", b)
	}
	x.callAs("no room for an attempt", one, opus, 429, "61")
	x.pass(time.Minute)
	first.reset()
	x.addRules("rules single { max-in-flight 1 }")
	two := x.key(`{"name":"two","limits":[{"period":"day","usd":9},{"period":"minute","calls":2}],"rules":"single"}`)
	x.callAs("room for two attempts, one at a time", two, opus, 200, "")
	if len(first.recorded()) != 1 {
		t.Errorf("the first backend got %d calls, want 1", len(first.recorded()))
	}
}

func TestAGeminiCallThatIsTooFastIsToldSo(t *testing.T) {
	x := newCleanGateway(t)
	const busy = `{"error":{"code":503,"message":"busy","status":"UNAVAILABLE"}}`
	for i, name := range []string{"g1", "g2"} {
		g := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(503)
			io.WriteString(w, busy)
		})
		x.admin("PUT", "/api/backends/"+name, fmt.Sprintf(`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":1,"output":1},"position":%d}`, g.server.URL, i), 200)
	}
	k := map[string]string{"x-goog-api-key": x.key(`{"name":"rpm","limits":[{"period":"day","usd":9},{"period":"minute","calls":1}]}`)}
	const body = `{"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"maxOutputTokens":10}}`
	if resp, b := x.doRaw("POST", pathGemini, k, body); resp.StatusCode != 503 || b != busy {
		t.Errorf("room for one attempt: got %d %s, want the first backend's own error", resp.StatusCode, b)
	}
	resp, b := x.doRaw("POST", pathGemini, k, body)
	assertGeminiError(t, resp, b, 429, "RESOURCE_EXHAUSTED")
	if got := resp.Header.Get("Retry-After"); got != "61" {
		t.Errorf("Retry-After is %q, want 61", got)
	}
}

func TestACountOfTokensIsHeldToTheLimitsOnCalls(t *testing.T) {
	began, release := make(chan bool, 1), make(chan bool)
	x := start(t, answer)
	fg := newFakeGoogle(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") == "slow" {
			began <- true
			<-release
		}
		io.WriteString(w, `{"totalTokens":42}`)
	})
	x.admin("PUT", "/api/backends/google", fmt.Sprintf(
		`{"base_url":%q,"credential_env":"IC_CREDENTIAL_GOOGLE","auth":"x-goog-api-key","formats":["gemini"],"check_models":{"gemini":"gemini-helium"},"estimate":{"input":1,"output":1},"position":2}`,
		fg.server.URL), 200)
	const body = `{"contents":[{"parts":[{"text":"hi"}]}]}`
	count := func(when, k string, want int) {
		t.Helper()
		if resp, b := x.do("POST", pathCount, k, body); resp.StatusCode != want {
			t.Errorf("%s: got %d %s, want %d", when, resp.StatusCode, b, want)
		}
		x.s.running.Wait()
	}

	k := x.key(`{"name":"rpm","limits":[{"period":"day","usd":9},{"period":"minute","calls":2,"tokens":1}]}`)
	count("the first", k, 200)
	count("the second", k, 200)
	count("the third in a minute", k, 429)
	x.pass(61 * time.Second)
	count("a minute later", k, 200)

	one := restrictedKey(x, "max-in-flight 1")
	ended := make(chan int)
	go func() {
		resp, _ := x.doRaw("POST", pathCount, map[string]string{"x-goog-api-key": one, "User-Agent": "slow"}, body)
		ended <- resp.StatusCode
	}()
	<-began
	if resp, b := x.do("POST", pathCount, one, body); resp.StatusCode != 429 {
		t.Errorf("one beside another: got %d %s, want 429", resp.StatusCode, b)
	}
	close(release)
	if status := <-ended; status != 200 {
		t.Errorf("the slow one got %d", status)
	}
	x.s.running.Wait()
	count("after the slow one", one, 200)
}
