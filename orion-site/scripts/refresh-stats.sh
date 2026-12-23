#!/bin/sh
# Copyright (c) Chanchunhou. All rights reserved. Licensed under the MIT License.
set -eu

# Keep the bearer credential out of both process arguments and site assets.
token=$(cat "$HOME/.config/orion/stats-refresh")
test -n "$token"
printf 'Authorization: Bearer %s\n' "$token" |
  curl --silent --show-error --fail --max-time 25 -X POST -H @- \
    https://orion-project-stats.orion-ann.workers.dev/v1/stats/refresh
printf '\n'
