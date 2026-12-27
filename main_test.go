package main

import (
	"bytes"
	"io"
	stdlog "log"
	"log/slog"
	"strings"
	"testing"
)

// Go's HTTP client writes the bytes that a backend sends after the end of an answer to the log of the
// standard library, and offers no setting for it.
func TestTheGatewayKeepsTheLogOfTheHTTPClientOut(t *testing.T) {
	was := stdlog.Writer()
	defer stdlog.SetOutput(was)
	var out bytes.Buffer
	stdlog.SetOutput(&out)
	t.Setenv("IC_ADMIN_TOKEN", strings.Repeat("a", 32))
	t.Setenv("IC_DATABASE_URL", "")
	t.Setenv("IC_SENTRY_DSN", "")
	if err := run(nil, io.Discard, slog.New(slog.DiscardHandler)); err == nil || !strings.Contains(err.Error(), "IC_DATABASE_URL") {
		t.Fatalf("got %v", err)
	}
	stdlog.Print("text of an answer")
	if out.Len() > 0 {
		t.Errorf("logged %q", out.String())
	}
}
