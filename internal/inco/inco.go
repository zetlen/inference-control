// Package inco is the administrator's command line for an inference-control server. It shows caller keys
// and what they have spent, and resets a key's limits, through the server's admin API.
package inco

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"
)

const usage = `Usage: inco COMMAND

Commands:
  keys         List the caller keys.
  usage KEY    Show what a key has spent against each of its limits.
  reset KEY    Stop the calls made so far from counting against a key's limits.

KEY is a key's id or its name. inco -version prints the version.

Environment:
  INCO_URL     The server's address. Default: http://127.0.0.1:8080
  INCO_TOKEN   The server's administrator token (IC_ADMIN_TOKEN on the server).
`

// Version is the release that inco was built from. The build sets it with -ldflags "-X ...inco.Version=v1.2.3".
var Version = "dev"

// Run carries out one command and returns the process's exit status: 0 for success, 1 for a failure, and 2
// for a command line that cannot be read.
func Run(args []string, getenv func(string) string, now time.Time, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	if args[0] == "help" || args[0] == "-h" || args[0] == "--help" {
		fmt.Fprint(stdout, usage)
		return 0
	}
	if args[0] == "-version" || args[0] == "--version" {
		fmt.Fprintln(stdout, Version)
		return 0
	}
	want := map[string]int{"keys": 1, "usage": 2, "reset": 2}[args[0]]
	if want == 0 || len(args) != want {
		fmt.Fprint(stderr, usage)
		return 2
	}
	token := getenv("INCO_TOKEN")
	if token == "" {
		fmt.Fprintln(stderr, "inco: set INCO_TOKEN to the server's administrator token.")
		return 1
	}
	base := strings.TrimRight(getenv("INCO_URL"), "/")
	if base == "" {
		base = "http://127.0.0.1:8080"
	}
	c := client{base: base, token: token}
	var err error
	switch args[0] {
	case "keys":
		err = c.listKeys(stdout, now)
	case "usage":
		err = c.showUsage(stdout, args[1], "GET", "usage")
	case "reset":
		err = c.showUsage(stdout, args[1], "POST", "reset")
	}
	if err != nil {
		fmt.Fprintf(stderr, "inco: %v\n", err)
		return 1
	}
	return 0
}

type client struct{ base, token string }

// do sends one admin request and decodes its JSON answer into v.
func (c client) do(method, path string, v any) error {
	req, err := http.NewRequest(method, c.base+path, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		var refusal struct{ Error struct{ Message string } }
		if json.Unmarshal(body, &refusal) == nil && refusal.Error.Message != "" {
			return errors.New(refusal.Error.Message)
		}
		return fmt.Errorf("%s %s answered %s", method, path, resp.Status)
	}
	return json.Unmarshal(body, v)
}

type limit struct {
	Period string       `json:"period"`
	USD    *json.Number `json:"usd"`
	Tokens *int64       `json:"tokens"`
	Calls  *int64       `json:"calls"`
}

type key struct {
	ID        int64      `json:"id"`
	Name      string     `json:"name"`
	Limits    []limit    `json:"limits"`
	ExpiresAt *time.Time `json:"expires_at"`
	RevokedAt *time.Time `json:"revoked_at"`
	ResetAt   *time.Time `json:"reset_at"`
}

func (c client) keys() ([]key, error) {
	var answer struct{ Keys []key }
	err := c.do("GET", "/api/keys", &answer)
	return answer.Keys, err
}

// find returns the key whose id or name is ref.
func (c client) find(ref string) (key, error) {
	keys, err := c.keys()
	if err != nil {
		return key{}, err
	}
	id, isID := strconv.ParseInt(ref, 10, 64)
	var named []key
	for _, k := range keys {
		if isID == nil && k.ID == id {
			return k, nil
		}
		if k.Name == ref {
			named = append(named, k)
		}
	}
	switch len(named) {
	case 0:
		return key{}, fmt.Errorf("there is no key %q", ref)
	case 1:
		return named[0], nil
	}
	ids := make([]string, len(named))
	for i, k := range named {
		ids[i] = strconv.FormatInt(k.ID, 10)
	}
	return key{}, fmt.Errorf("%d keys are named %q. Name one by its id: %s", len(named), ref, strings.Join(ids, ", "))
}

func (c client) listKeys(out io.Writer, now time.Time) error {
	keys, err := c.keys()
	if err != nil {
		return err
	}
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "ID\tNAME\tSTATE\tLIMITS")
	for _, k := range keys {
		parts := make([]string, len(k.Limits))
		for i, l := range k.Limits {
			var amounts []string
			if l.USD != nil {
				amounts = append(amounts, dollars(*l.USD))
			}
			if l.Tokens != nil {
				amounts = append(amounts, count(*l.Tokens, "token"))
			}
			if l.Calls != nil {
				amounts = append(amounts, count(*l.Calls, "call"))
			}
			parts[i] = fmt.Sprintf("%s a %s", strings.Join(amounts, " and "), l.Period)
			if l.Period == "total" {
				parts[i] = fmt.Sprintf("%s in total", strings.Join(amounts, " and "))
			}
		}
		fmt.Fprintf(w, "%d\t%s\t%s\t%s\n", k.ID, k.Name, state(k, now), strings.Join(parts, ", "))
	}
	return w.Flush()
}

func state(k key, now time.Time) string {
	switch {
	case k.RevokedAt != nil:
		return "revoked"
	case k.ExpiresAt != nil && !k.ExpiresAt.After(now):
		return "expired"
	}
	return "active"
}

type limitStatus struct {
	Period          string       `json:"period"`
	USD             *json.Number `json:"usd"`
	SpentUSD        *json.Number `json:"spent_usd"`
	RemainingUSD    *json.Number `json:"remaining_usd"`
	Tokens          *int64       `json:"tokens"`
	SpentTokens     *int64       `json:"spent_tokens"`
	RemainingTokens *int64       `json:"remaining_tokens"`
	Calls           *int64       `json:"calls"`
	SpentCalls      *int64       `json:"spent_calls"`
	RemainingCalls  *int64       `json:"remaining_calls"`
	ResetsAt        *time.Time   `json:"resets_at"`
}

// showUsage prints a key's spending against each limit, after the admin request at /api/keys/{id}/action.
func (c client) showUsage(out io.Writer, ref, method, action string) error {
	k, err := c.find(ref)
	if err != nil {
		return err
	}
	var status struct{ Limits []limitStatus }
	if err := c.do(method, fmt.Sprintf("/api/keys/%d/%s", k.ID, action), &status); err != nil {
		return err
	}
	if action == "reset" {
		fmt.Fprintf(out, "Reset the limits of key %d (%s).\n\n", k.ID, k.Name)
	} else {
		fmt.Fprintf(out, "Key %d (%s)", k.ID, k.Name)
		if k.ResetAt != nil {
			fmt.Fprintf(out, ", counting calls since %s", stamp(*k.ResetAt))
		}
		fmt.Fprint(out, "\n\n")
	}
	w := tabwriter.NewWriter(out, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(w, "PERIOD\tSPENT\tLIMIT\tLEFT\tNEXT PERIOD\t")
	for _, l := range status.Limits {
		next := "-"
		if l.ResetsAt != nil {
			next = stamp(*l.ResetsAt)
		}
		if l.USD != nil {
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t\n", l.Period, dollars(*l.SpentUSD), dollars(*l.USD), dollars(*l.RemainingUSD), next)
		}
		if l.Tokens != nil {
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t\n", l.Period, count(*l.SpentTokens, "token"), count(*l.Tokens, "token"), count(*l.RemainingTokens, "token"), next)
		}
		if l.Calls != nil {
			fmt.Fprintf(w, "%s\t%s\t%s\t%s\t%s\t\n", l.Period, count(*l.SpentCalls, "call"), count(*l.Calls, "call"), count(*l.RemainingCalls, "call"), next)
		}
	}
	return w.Flush()
}

// dollars writes an amount as the server sent it, without the trailing zeros past the cents.
func dollars(n json.Number) string {
	s := n.String()
	if whole, frac, ok := strings.Cut(s, "."); ok {
		frac = strings.TrimRight(frac, "0")
		for len(frac) < 2 {
			frac += "0"
		}
		s = whole + "." + frac
	}
	return "$" + s
}

func count(n int64, unit string) string {
	if n == 1 {
		return "1 " + unit
	}
	return fmt.Sprintf("%d %ss", n, unit)
}

func stamp(t time.Time) string { return t.UTC().Format("2006-01-02 15:04 UTC") }
