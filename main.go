// inference-control is one address for every AI model, with a key and limits for each caller.
package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

func main() {
	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))
	if err := run(log); err != nil {
		log.Error("stopped", "error", err)
		os.Exit(1)
	}
}

func run(log *slog.Logger) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	token := os.Getenv("IC_ADMIN_TOKEN")
	if len(token) < 32 {
		return errors.New("IC_ADMIN_TOKEN must be at least 32 characters")
	}
	db := os.Getenv("IC_DATABASE_URL")
	if db == "" {
		return errors.New("IC_DATABASE_URL is not set")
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
	s := newServer(st, token, os.Getenv, time.Now, log)
	watchDone := make(chan struct{})
	go func() {
		defer close(watchDone)
		s.watchBackends(ctx, checkPoll)
	}()
	web := &http.Server{Addr: addr, Handler: s.handler(), ReadHeaderTimeout: 10 * time.Second}
	failed := make(chan error, 1)
	go func() { failed <- web.ListenAndServe() }()
	log.Info("listening", "address", addr)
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
