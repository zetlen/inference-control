package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/getsentry/sentry-go"
	"github.com/jackc/pgx/v5/pgconn"
)

const (
	// reportFlush bounds how long the end of the process waits for events to be sent.
	reportFlush = 2 * time.Second
	// reportEvery is how long a failure that repeats is not reported again. An outage of the database fails
	// every health check and every call.
	reportEvery = 10 * time.Minute
)

// ownError is an error whose text this program wrote. Only such a text is reported, so it must hold nothing
// from a request, an answer or a credential.
type ownError string

func (e ownError) Error() string { return string(e) }

// reporter sends unexpected failures to an error tracker that speaks Sentry's protocol. A nil reporter
// reports nothing and changes nothing.
type reporter struct {
	client *sentry.Client
	now    func() time.Time

	mu   sync.Mutex
	sent map[string]time.Time // when each kind of failure was last reported
}

// startReporting returns nil when IC_SENTRY_DSN is unset, or is malformed, which it warns of.
func startReporting(env func(string) string, now func() time.Time, log *slog.Logger) *reporter {
	dsn := strings.TrimSpace(env("IC_SENTRY_DSN"))
	if dsn == "" {
		return nil
	}
	if validDSN(dsn) {
		client, err := sentry.NewClient(sentry.ClientOptions{
			Dsn:                  dsn,
			Environment:          strings.TrimSpace(env("IC_SENTRY_ENVIRONMENT")),
			Release:              cmp.Or(strings.TrimSpace(env("IC_SENTRY_RELEASE")), version),
			DisableClientReports: true,
			// The SDK's integrations add the program's modules, facts about the machine and SENTRY_TAGS_* variables.
			Integrations: func([]sentry.Integration) []sentry.Integration { return nil },
		})
		if err == nil {
			return &reporter{client: client, now: now, sent: map[string]time.Time{}}
		}
	}
	// The DSN holds a key, and an error about it can quote it.
	log.Warn("errors are not reported, because IC_SENTRY_DSN is not of the form https://PUBLIC_KEY@HOST/PROJECT_NUMBER")
	return nil
}

func validDSN(dsn string) bool {
	u, err := url.Parse(dsn)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User.Username() == "" {
		return false
	}
	_, err = strconv.ParseUint(u.Path[strings.LastIndex(u.Path, "/")+1:], 10, 64)
	return err == nil
}

// logger returns a logger that writes what log does, and reports the records that are errors.
func (r *reporter) logger(log *slog.Logger) *slog.Logger {
	if r == nil {
		return log
	}
	return slog.New(reportingHandler{log.Handler(), r})
}

type reportingHandler struct {
	slog.Handler
	to *reporter
}

func (h reportingHandler) WithAttrs(a []slog.Attr) slog.Handler {
	return reportingHandler{h.Handler.WithAttrs(a), h.to}
}

func (h reportingHandler) WithGroup(name string) slog.Handler {
	return reportingHandler{h.Handler.WithGroup(name), h.to}
}

func (h reportingHandler) Handle(ctx context.Context, rec slog.Record) error {
	err := h.Handler.Handle(ctx, rec)
	if rec.Level < slog.LevelError {
		return err
	}
	var cause error
	tags := map[string]string{}
	// Only these fields are reported, because another one could hold anything.
	rec.Attrs(func(a slog.Attr) bool {
		switch a.Key {
		case "error":
			cause, _ = a.Value.Any().(error)
		case "call", "backend":
			tags[a.Key] = a.Value.String()
		}
		return true
	})
	h.to.failure(rec.Message, cause, tags)
	return err
}

// failure reports an error under a message, which must be a constant.
func (r *reporter) failure(message string, err error, tags map[string]string) {
	// A caller that hangs up cancels the queries of its request.
	if errors.Is(err, context.Canceled) {
		return
	}
	what := describe(err)
	kind := []string{message, what}
	if message == healthCheckFailed {
		// Its error changes in the course of one outage, such as from a refused connection to a timeout.
		kind = kind[:1]
	}
	stack := sentry.NewStacktrace()
	// What logged the error is of interest, and not how the log works.
	if i := slices.IndexFunc(stack.Frames, func(f sentry.Frame) bool { return f.Module == "log/slog" }); i >= 0 {
		stack.Frames = stack.Frames[:i]
	}
	r.send(sentry.LevelError, sentry.Exception{Type: message, Value: what, Stacktrace: stack}, kind, tags)
}

// panicked reports a panic. A deferred function must call it, so that the stack is still that of the panic.
func (r *reporter) panicked(p any) {
	what := fmt.Sprintf("%T", p) // the value can hold the text of a request
	if err, ok := p.(error); ok {
		what = describe(err)
	}
	stack := sentry.NewStacktrace()
	where := ""
	if n := len(stack.Frames); n > 0 {
		where = stack.Frames[n-1].Module + "." + stack.Frames[n-1].Function
	}
	r.send(sentry.LevelFatal, sentry.Exception{Type: "panic", Value: what, Stacktrace: stack}, []string{"panic", where}, nil)
}

// send queues an event, unless one of its kind was sent a short time ago. It does not wait for the network.
func (r *reporter) send(level sentry.Level, e sentry.Exception, kind []string, tags map[string]string) {
	id, now := strings.Join(kind, "\n"), r.now()
	r.mu.Lock()
	last, repeated := r.sent[id]
	repeated = repeated && now.Sub(last) < reportEvery
	if !repeated {
		r.sent[id] = now
	}
	r.mu.Unlock()
	if repeated {
		return
	}
	// The SDK takes every frame for a library's in a binary built with -trimpath, as the image's is.
	for i, f := range e.Stacktrace.Frames {
		e.Stacktrace.Frames[i].InApp = f.Module == "main"
	}
	event := sentry.NewEvent()
	event.Level, event.Exception, event.Fingerprint, event.Tags = level, []sentry.Exception{e}, kind, tags
	r.client.CaptureEvent(event, nil, nil)
}

// handler reports the panics of h, and lets net/http see them as it would have.
func (r *reporter) handler(h http.Handler) http.Handler {
	if r == nil {
		return h
	}
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		defer func() {
			if p := recover(); p != nil {
				if p != http.ErrAbortHandler {
					r.panicked(p)
				}
				panic(p)
			}
		}()
		h.ServeHTTP(w, req)
	})
}

// crash is deferred by a goroutine whose panic ends the process, and sends the event before it does.
func (r *reporter) crash() {
	if r == nil {
		return
	}
	if p := recover(); p != nil {
		r.panicked(p)
		r.client.Flush(reportFlush)
		panic(p)
	}
}

// stop reports the error that ends the program, if there is one, and sends what is waiting.
func (r *reporter) stop(err error) {
	if r == nil {
		return
	}
	if err != nil {
		r.failure("stopped", err, nil)
	}
	r.client.Flush(reportFlush)
}

// describe names the types of an error and of those it wraps. The text of an error can quote a request, an
// answer, an address with a key in it or a value in the database, so it is used only where it cannot.
func describe(err error) string {
	if err == nil {
		return ""
	}
	what := fmt.Sprintf("%T", err)
	switch e := err.(type) {
	case ownError, syscall.Errno, runtime.Error:
		what = err.Error()
	case *pgconn.PgError:
		what = "SQLSTATE " + e.Code
	}
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		what = err.Error()
	}
	var under []error
	switch e := err.(type) {
	case interface{ Unwrap() error }:
		under = []error{e.Unwrap()}
	case interface{ Unwrap() []error }:
		under = e.Unwrap()
	}
	for _, u := range under {
		if u != nil {
			what += ": " + describe(u)
		}
	}
	return what
}
