package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jackc/pgx/v5/pgconn"
)

// tracker is an error tracker on this machine.
type tracker struct {
	dsn string

	mu   sync.Mutex
	sent []string
}

func startTracker(t *testing.T) *tracker {
	t.Helper()
	tr := &tracker{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		tr.mu.Lock()
		defer tr.mu.Unlock()
		tr.sent = append(tr.sent, string(b))
	}))
	t.Cleanup(srv.Close)
	tr.dsn = strings.Replace(srv.URL, "://", "://public@", 1) + "/4"
	return tr
}

// received returns the envelopes that have arrived since it was last called.
func (tr *tracker) received() []string {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	got := tr.sent
	tr.sent = nil
	return got
}

func startTestReporter(t *testing.T, dsn string, now func() time.Time) *reporter {
	t.Helper()
	errs := startReporting(func(name string) string {
		return map[string]string{"IC_SENTRY_DSN": dsn, "IC_SENTRY_ENVIRONMENT": "staging", "IC_SENTRY_RELEASE": "v9.8.7"}[name]
	}, now, slog.New(slog.DiscardHandler))
	if errs == nil {
		t.Fatal("a valid DSN was refused")
	}
	t.Cleanup(errs.client.Close)
	return errs
}

// onlyEvent sends what is waiting and returns the only envelope that arrives.
func onlyEvent(t *testing.T, errs *reporter, tr *tracker) string {
	t.Helper()
	if !errs.client.Flush(30 * time.Second) {
		t.Fatal("the events were not sent")
	}
	got := tr.received()
	if len(got) != 1 {
		t.Fatalf("%d events arrived, want 1: %s", len(got), got)
	}
	return got[0]
}

func fixedTime() time.Time { return time.Date(2026, 3, 10, 12, 0, 0, 0, time.UTC) }

func wantEvent(t *testing.T, event string, want, never []string) {
	t.Helper()
	for _, s := range want {
		if !strings.Contains(event, s) {
			t.Errorf("the event lacks %q: %s", s, event)
		}
	}
	for _, s := range never {
		if strings.Contains(event, s) {
			t.Errorf("the event holds %q: %s", s, event)
		}
	}
}

func TestErrorsAreNotReportedWithoutAUsableDSN(t *testing.T) {
	for name, dsn := range map[string]string{
		"unset": "", "blank": " ", "not an address": "://k3y", "no key": "https://k3y.example/4", "no project": "https://k3y@errors.example",
		"a project that is not a number": "https://k3y@errors.example/four", "another scheme": "ftp://k3y@errors.example/4", "a bad port": "https://k3y@errors.example:99x/4",
	} {
		t.Run(name, func(t *testing.T) {
			var out bytes.Buffer
			errs := startReporting(func(n string) string { return map[string]string{"IC_SENTRY_DSN": dsn}[n] }, fixedTime, slog.New(slog.NewJSONHandler(&out, nil)))
			if errs != nil {
				t.Error("reporting started")
			}
			want := 1
			if strings.TrimSpace(dsn) == "" {
				want = 0
			}
			if got := strings.Count(out.String(), `"level":"WARN"`); got != want || strings.Count(out.String(), "\n") != want {
				t.Errorf("logged %q, want %d warnings", out.String(), want)
			}
			if strings.Contains(out.String(), "k3y") {
				t.Errorf("the warning repeats the DSN: %s", out.String())
			}
		})
	}
}

func TestAFailureAtTheStartIsReportedBeforeTheProgramEnds(t *testing.T) {
	was := version
	t.Cleanup(func() { version = was })
	version = "v1.2.3-test"
	tr := startTracker(t)
	t.Setenv("IC_SENTRY_DSN", tr.dsn)
	t.Setenv("IC_SENTRY_ENVIRONMENT", "staging")
	t.Setenv("IC_SENTRY_RELEASE", "")
	t.Setenv("IC_ADMIN_TOKEN", testAdmin)
	t.Setenv("IC_DATABASE_URL", "postgres://gateway:p4ssword@db.example:port/calls")
	if err := run(nil, io.Discard, slog.New(slog.DiscardHandler)); err == nil {
		t.Fatal("the program started without a database")
	}
	got := tr.received()
	if len(got) != 1 {
		t.Fatalf("%d events arrived, want 1: %s", len(got), got)
	}
	wantEvent(t, got[0], []string{`"stopped"`, "ParseConfigError", `"environment":"staging"`, `"release":"v1.2.3-test"`},
		[]string{"p4ssword", "db.example", "gateway:", testAdmin})
}

func TestALoggedErrorIsReportedWithoutItsText(t *testing.T) {
	t.Parallel()
	const private = "pr1vate"
	for name, c := range map[string]struct {
		err  error
		want string
	}{
		"an address with a key": {&url.Error{Op: "Post", URL: "https://backend.example/?key=" + private, Err: io.ErrUnexpectedEOF}, "*url.Error: unexpected EOF"},
		"an error of Postgres":  {fmt.Errorf("settle: %w", &pgconn.PgError{Code: "22P02", Message: "invalid input: " + private, Detail: private}), "SQLSTATE 22P02"},
		"JSON of a request":     {json.Unmarshal([]byte(`{"`+private+`":x}`), &struct{}{}), "*json.SyntaxError"},
		"an answer":             {errors.New("the backend said " + private), "*errors.errorString"},
		"several at once":       {errors.Join(ownError("a variable is not set"), errors.New(private)), "a variable is not set"},
	} {
		t.Run(name, func(t *testing.T) {
			tr := startTracker(t)
			errs := startTestReporter(t, tr.dsn, fixedTime)
			var plain, out bytes.Buffer
			record := func(log *slog.Logger) {
				log.Error("cannot record a call", "call", 17, "backend", "openrouter", "error", c.err, "body", private)
			}
			dropTime := &slog.HandlerOptions{ReplaceAttr: func(_ []string, a slog.Attr) slog.Attr {
				if a.Key == slog.TimeKey {
					return slog.Attr{}
				}
				return a
			}}
			record(slog.New(slog.NewJSONHandler(&plain, dropTime)))
			record(errs.logger(slog.New(slog.NewJSONHandler(&out, dropTime))))
			if out.String() != plain.String() {
				t.Errorf("the log has %s, want %s", out.String(), plain.String())
			}
			wantEvent(t, onlyEvent(t, errs, tr), []string{"cannot record a call", c.want, `"call":"17"`, `"backend":"openrouter"`, `"environment":"staging"`, `"release":"v9.8.7"`,
				"TestALoggedErrorIsReportedWithoutItsText"}, []string{private})
		})
	}
}

func TestAFailedCallIsReportedWithNothingFromItsRequest(t *testing.T) {
	x := start(t, answer)
	tr := startTracker(t)
	errs := startTestReporter(t, tr.dsn, x.now)
	x.s.log = errs.logger(x.s.log)

	if resp, _ := x.do("POST", pathMessages, "ic-unknown", opus); resp.StatusCode != 401 {
		t.Fatalf("a call with an unknown key: got %d, want 401", resp.StatusCode)
	}
	x.s.log.Warn("the backend did not answer", "error", io.EOF)
	x.s.store.db.Close()
	resp, body := x.doRaw("POST", "/v1beta/models/gemini-helium:generateContent?key=ic-qu3ry", map[string]string{"X-Goog-Api-Key": "ic-h3ader", "User-Agent": "pr0gram"},
		`{"contents":[{"parts":[{"text":"pr0mpt"}]}]}`)
	if resp.StatusCode != 500 {
		t.Fatalf("a call without a database: got %d %s, want 500", resp.StatusCode, body)
	}
	// It is the only event, so the refusal and the warning were not reported.
	wantEvent(t, onlyEvent(t, errs, tr), []string{"request failed", "serveGemini"},
		[]string{"ic-", "pr0gram", "pr0mpt", "gemini-helium", "127.0.0.1:" + strings.Split(x.url, ":")[2], testAdmin, "backend-secret"})
}

func TestAnOutageOfTheDatabaseIsOneIssueAndFewEvents(t *testing.T) {
	x := start(t, answer)
	tr := startTracker(t)
	errs := startTestReporter(t, tr.dsn, x.now)
	x.s.log = errs.logger(x.s.log)
	const issue = `"fingerprint":["health check failed"]`

	x.s.store.db.Close()
	for range 3 {
		x.do("GET", "/healthz", "", "")
	}
	wantEvent(t, onlyEvent(t, errs, tr), []string{issue}, nil)
	x.pass(reportEvery)
	x.s.log.Error(healthCheckFailed, "error", io.EOF) // another error of the same outage
	wantEvent(t, onlyEvent(t, errs, tr), []string{issue}, nil)
}

func TestAPanicInAHandlerIsReportedOnceAndRaisedAgain(t *testing.T) {
	t.Parallel()
	tr := startTracker(t)
	errs := startTestReporter(t, tr.dsn, fixedTime)
	logs := &lockedBuffer{}
	srv := httptest.NewUnstartedServer(nil)
	srv.Config = newWebServer("", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/abort" {
			panic(http.ErrAbortHandler)
		}
		b, _ := io.ReadAll(r.Body)
		panic("cannot read " + string(b))
	}), slog.New(slog.NewJSONHandler(logs, nil)), errs)
	srv.Start()
	defer srv.Close()
	for _, path := range []string{"/abort", "/call?key=qu3ry"} {
		if resp, err := http.Post(srv.URL+path, "text/plain", strings.NewReader("pr0mpt")); err == nil {
			resp.Body.Close()
			t.Errorf("POST %s was answered with %d, want a broken connection", path, resp.StatusCode)
		}
	}
	srv.Close() // net/http has logged the panics when the connections have ended
	wantEvent(t, onlyEvent(t, errs, tr), []string{`"panic"`, "TestAPanicInAHandlerIsReportedOnceAndRaisedAgain"}, []string{"pr0mpt", "qu3ry", "cannot read"})
	if n := strings.Count(logs.String(), "http: panic serving"); n != 1 {
		t.Errorf("net/http logged %d panics, want 1: %s", n, logs.String())
	}
}

func TestAPanicInTheBackgroundIsSentBeforeItEndsTheProcess(t *testing.T) {
	t.Parallel()
	tr := startTracker(t)
	errs := startTestReporter(t, tr.dsn, fixedTime)
	raised := make(chan any)
	go func() {
		defer func() { raised <- recover() }()
		defer errs.crash()
		var none []int
		_ = none[len(tr.dsn)]
	}()
	if <-raised == nil {
		t.Error("the panic was swallowed")
	}
	// Nothing is flushed here, because the process would be gone.
	got := tr.received()
	if len(got) != 1 {
		t.Fatalf("%d events arrived, want 1: %s", len(got), got)
	}
	wantEvent(t, got[0], []string{`"panic"`, "index out of range"}, nil)
}

func TestAnErrorTrackerThatNeverAnswersHoldsNothingUp(t *testing.T) {
	t.Parallel()
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { <-release }))
	t.Cleanup(srv.Close)
	errs := startTestReporter(t, strings.Replace(srv.URL, "://", "://public@", 1)+"/4", fixedTime)
	// This runs before the reporter and the tracker are closed, so each step below ends without an answer.
	t.Cleanup(func() { close(release) })
	log := errs.logger(slog.New(slog.DiscardHandler))
	for i := range 1000 {
		log.Error("request failed", "error", ownError(fmt.Sprint("failure ", i)))
	}
	errs.stop(errors.New("the end"))
}
