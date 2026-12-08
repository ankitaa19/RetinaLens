#!/bin/sh
set -eu
cd "$(dirname "$0")/../frontend"
exec npm run dev -- --hostname 127.0.0.1
