// inco is the administrator's command line for an inference-control server.
package main

import (
	"os"
	"time"

	"github.com/zetlen/inference-control/internal/inco"
)

func main() {
	os.Exit(inco.Run(os.Args[1:], os.Getenv, time.Now(), os.Stdout, os.Stderr))
}
