#!/usr/bin/env bash
# The server's test suite on Linux, with a Postgres of its own: what CI runs, on any machine with Docker.
#
#   scripts/test-linux.sh [name ...]     only the test files whose names contain one of these
#   TEST_SHARDS=8 (default)              how many files run at once
#
# The working tree is copied into the container (uncommitted changes included, .env and node_modules not) and never
# written to. Both containers and all their data are removed however this ends; only the two base images stay in
# Docker's cache. A run killed outright (kill -9, Docker restarted) is cleared by the next one.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
node_image=node:26-alpine3.25
pg_image=postgres:18-alpine
name="uchiyomi-test-$$"
label=uchiyomi.test.pid

remove_run() { # remove_run <pid>: that run's containers, with their volumes
  local ids
  ids="$(docker ps -aq --filter "label=$label=$1")"
  # shellcheck disable=SC2086 # one id per word
  [ -z "$ids" ] || docker rm -fv $ids >/dev/null 2>&1 || true
}

# Runs whose script is gone.
for pid in $(docker ps -a --filter "label=$label" --format "{{.Label \"$label\"}}" | sort -u); do
  kill -0 "$pid" 2>/dev/null || remove_run "$pid"
done

trap 'remove_run $$' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

docker run -d --name "$name-pg" --label "$label=$$" --tmpfs /var/lib/postgresql \
  -e POSTGRES_USER=test -e POSTGRES_PASSWORD=test -e POSTGRES_DB=uchiyomi_test \
  "$pg_image" -c fsync=off -c full_page_writes=off -c max_connections=400 >/dev/null

# As `node`, never root: root ignores file modes, and several tests are about them. In the background with `wait`, so a
# signal is acted on at once instead of when the suite ends. In Postgres's network, so the database is at 127.0.0.1 as in
# CI: publicConnection.test.ts allows no name to be looked up while it runs, the database's included.
docker run --init --name "$name-node" --label "$label=$$" --network "container:$name-pg" -v "$repo:/src:ro" \
  -e TEST_DATABASE_URL="postgres://test:test@127.0.0.1:5432/uchiyomi_test" -e TEST_SHARDS="${TEST_SHARDS:-8}" \
  ${TEST_TIMEOUT_MS:+-e TEST_TIMEOUT_MS="$TEST_TIMEOUT_MS"} ${TEST_FILE_TIMEOUT_MS:+-e TEST_FILE_TIMEOUT_MS="$TEST_FILE_TIMEOUT_MS"} \
  "$node_image" sh -euc '
    apk add -q --no-progress bash git tar
    mkdir /w
    tar -C /src --exclude=node_modules --exclude=.git --exclude=.worktrees --exclude=.env --exclude=.next \
      --exclude=./web/out --exclude=./bff/dist --exclude=./desktop/dist --exclude=./desktop/resources -cf - . | tar -C /w -xf -
    chown -R node:node /w
    cd /w/bff
    exec su node -c "npm ci --no-audit --no-fund --loglevel=error && exec node test/run-shards.mjs \"\$@\"" -- node "$@"
  ' sh "$@" &
wait $!
