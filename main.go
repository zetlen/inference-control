// inference-control is one address for every AI model, with a key and limits for each caller.
package main

import (
	"context"
	"fmt"
	"io"
	stdlog "log"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

var version = "dev"

func main() {
	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	if err := run(os.Args[1:], os.Stdout, log); err != nil {
		log.Error("stopped", "error", err)
		os.Exit(1)
	}
}

func run(args []string, out io.Writer, log *slog.Logger) error {
	// A long option has two dashes, so that it cannot be mistaken for a cluster of short ones.
	switch {
	case len(args) == 1 && args[0] == "--version":
		_, err := fmt.Fprintln(out, version)
		return err
	case len(args) > 0:
		return fmt.Errorf("inference-control takes no arguments but --version, and was given %q", args)
	}
	errs := startReporting(os.Getenv, time.Now, log)
	defer errs.crash()
	err := serve(log, errs)
	errs.stop(err)
	return err
}

// serve answers calls until the process is told to stop and the calls that are running have finished.
func serve(log *slog.Logger, errs *reporter) error {
	// Go's HTTP client writes here what a backend sends after the end of an answer, which can be its text.
	stdlog.SetOutput(io.Discard)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	token := os.Getenv("IC_ADMIN_TOKEN")
	if len(token) < 32 {
		return ownError("IC_ADMIN_TOKEN must be at least 32 characters")
	}
	db := os.Getenv("IC_DATABASE_URL")
	if db == "" {
		return ownError("IC_DATABASE_URL is not set")
	}
	addr := os.Getenv("IC_LISTEN")
	if addr == "" {
		addr = "127.0.0.1:8080"
	}
	st, err := openStore(ctx, db)
	if err != nil {
		return err
	}
	defer st.db.Close()
	s := newServer(st, token, os.Getenv, time.Now, errs.logger(log))
	watchDone := make(chan struct{})
	go func() {
		defer close(watchDone)
		defer errs.crash()
		s.watchBackends(ctx, checkPoll)
	}()
	web := newWebServer(addr, s.handler(), log, errs)
	failed := make(chan error, 1)
	go func() { failed <- web.ListenAndServe() }()
	log.Info("listening", "address", addr, "version", version)
	select {
	case err := <-failed:
		stop()
		<-watchDone
		return err
	case <-ctx.Done():
	}
	// Calls that are still running finish, so that their use is recorded. One that does not finish in
	// time keeps counting the most it could use.
	end, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	err = web.Shutdown(end)
	done := make(chan struct{})
	go func() { s.running.Wait(); close(done) }()
	select {
	case <-done:
	case <-end.Done():
	}
	<-watchDone
	return err
}

// newWebServer logs with log, which does not report: net/http logs a handler's panic with its value, and errs
// has reported the panic already.
func newWebServer(addr string, h http.Handler, log *slog.Logger, errs *reporter) *http.Server {
	return &http.Server{Addr: addr, Handler: errs.handler(h), ReadHeaderTimeout: 10 * time.Second, ErrorLog: slog.NewLogLogger(log.Handler(), slog.LevelError)}
}
