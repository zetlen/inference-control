package inco

import (
	"bytes"
	"testing"
	"time"
)

func TestVersionFlagPrintsTheVersionWithoutAToken(t *testing.T) {
	var out, errs bytes.Buffer
	code := Run([]string{"--version"}, func(string) string { return "" }, time.Time{}, &out, &errs)
	if code != 0 || out.String() != Version+"\n" {
		t.Errorf("inco --version: exit %d, printed %q, errors %q", code, out.String(), errs.String())
	}
}

func TestALongOptionWithOneDashIsRefused(t *testing.T) {
	var out, errs bytes.Buffer
	if code := Run([]string{"-version"}, func(string) string { return "" }, time.Time{}, &out, &errs); code != 2 || out.Len() != 0 {
		t.Errorf("inco -version: exit %d, printed %q", code, out.String())
	}
}
