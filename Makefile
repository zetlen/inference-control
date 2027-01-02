.PHONY: check test image inco

IMAGE ?= inference-control:dev
VERSION ?= dev
# Each test opens up to 11 connections, and Postgres allows 97 by default.
GO_TEST = go test -race -shuffle=on -parallel 8 ./...

# Linting and surface checks.
check:
	test -z "$$(gofmt -l .)"
	go vet ./...

# The merge gate. Runs the tests against a Postgres of their own, which is
# removed afterwards. With IC_TEST_DATABASE_URL set, it uses that one.
test: check
	@if [ -n "$$IC_TEST_DATABASE_URL" ]; then $(GO_TEST); exit; fi; \
	id=$$(docker run -d --rm -e POSTGRES_PASSWORD=test -p 127.0.0.1::5432 postgres:17) || exit 1; \
	trap 'docker stop -t 1 '$$id' >/dev/null' EXIT; \
	for i in $$(seq 60); do docker exec $$id pg_isready -q -h 127.0.0.1 -U postgres && break; sleep 0.5; done; \
	IC_TEST_DATABASE_URL="postgres://postgres:test@$$(docker port $$id 5432/tcp | head -1)/postgres" $(GO_TEST)

# Builds the container image locally for the host platform.
image:
	docker build --build-arg VERSION=$(VERSION) -t $(IMAGE) .

# Builds inco for each platform that CI runners download it for, into dist/ with a checksum file. The
# release workflow attaches these files to the GitHub release.
INCO_PLATFORMS = linux/amd64 linux/arm64 darwin/arm64
inco:
	rm -rf dist && mkdir dist
	for p in $(INCO_PLATFORMS); do \
		CGO_ENABLED=0 GOOS=$${p%/*} GOARCH=$${p#*/} go build -trimpath -ldflags="-s -w -X github.com/zetlen/inference-control/internal/inco.Version=$(VERSION)" -o dist/inco-$${p%/*}-$${p#*/} ./cmd/inco || exit 1; \
	done
	cd dist && shasum -a 256 inco-* > SHA256SUMS
