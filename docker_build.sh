#!/bin/bash
# Build and start the Docker container
#
# Usage:
#   bash docker_build.sh          # Build and start in foreground
#   bash docker_build.sh --detached  # Build and start in background
#   bash docker_build.sh --rebuild   # Force rebuild without cache

set -e

cd "$(dirname "$0")"

MODE=""
for arg in "$@"; do
    case $arg in
        --detached|-d) MODE="detached" ;;
        --rebuild) MODE="rebuild" ;;
        --help|-h)
            echo "Usage: $0 [--detached|-d] [--rebuild]"
            echo ""
            echo "Options:"
            echo "  --detached, -d   Run in background"
            echo "  --rebuild        Force rebuild without cache"
            echo "  --help, -h       Show this help"
            exit 0
            ;;
    esac
done

echo "=== Building Docker image ==="
if [ "$MODE" = "rebuild" ]; then
    docker compose build --no-cache
else
    docker compose build
fi

echo ""
echo "=== Starting container ==="
if [ "$MODE" = "detached" ]; then
    docker compose up -d
    echo ""
    echo "Server started in background on port 8891"
    echo "  Flask UI:    http://localhost:8891/"
    echo "  OpenAI API:  http://localhost:8891/v1/chat/completions"
    echo ""
    echo "View logs:  docker compose logs -f"
    echo "Stop:       docker compose down"
else
    docker compose up
fi
