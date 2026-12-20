.PHONY: check test image

IMAGE ?= inference-control:dev
VERSION ?= dev

# The merge gate.
check:
	test -z "$$(gofmt -l .)"
	go vet ./...
	$(MAKE) test

# Runs the tests against a Postgres of their own, which is removed afterwards. With IC_TEST_DATABASE_URL
# set, it uses that one.
test:
	@if [ -n "$$IC_TEST_DATABASE_URL" ]; then go test -race -shuffle=on ./...; exit; fi; \
	id=$$(docker run -d --rm -e POSTGRES_PASSWORD=test -p 127.0.0.1::5432 postgres:17) || exit 1; \
	trap 'docker stop -t 1 '$$id' >/dev/null' EXIT; \
	for i in $$(seq 60); do docker exec $$id pg_isready -q -h 127.0.0.1 -U postgres && break; sleep 0.5; done; \
	IC_TEST_DATABASE_URL="postgres://postgres:test@$$(docker port $$id 5432/tcp | head -1)/postgres" go test -race -shuffle=on ./...

# Builds the container image locally for the host platform.
image:
	docker build --build-arg VERSION=$(VERSION) -t $(IMAGE) .
