#!/bin/sh
# QNAP QTS / QuTS hero service controller for Disc Library MCP Worker (disc-node).
set -eu
umask 077

QPKG_NAME="DiscLibrary"
CONF="/etc/config/qpkg.conf"

if command -v getcfg >/dev/null 2>&1 && [ -f "$CONF" ]; then
    QPKG_ROOT="$(/sbin/getcfg "$QPKG_NAME" Install_Path -f "$CONF" 2>/dev/null || true)"
else
    QPKG_ROOT=""
fi
if [ -z "$QPKG_ROOT" ]; then
    QPKG_ROOT="$(cd "$(dirname "$0")" && pwd)"
fi

STATE_DIR="${DISC_LIBRARY_DATA:-$QPKG_ROOT/state}"
PID_FILE="$STATE_DIR/disc-node.pid"
LOG_FILE="$STATE_DIR/disc-node.log"
ENV_FILE="$QPKG_ROOT/worker.env"
NODE_BIN="$QPKG_ROOT/bin/disc-node"
CLI_BIN="$QPKG_ROOT/bin/disc-library"

mkdir -p "$STATE_DIR"

if [ -f "$ENV_FILE" ]; then
    # shellcheck disable=SC1090
    . "$ENV_FILE"
fi

export DISC_LIBRARY_DATA="$STATE_DIR"
export DISC_MEMORY_BUDGET_MODE="${DISC_MEMORY_BUDGET_MODE:-standard}"

is_running() {
    [ -f "$PID_FILE" ] || return 1
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

case "${1:-}" in
    start)
        if command -v getcfg >/dev/null 2>&1 && [ -f "$CONF" ]; then
            ENABLED="$(/sbin/getcfg "$QPKG_NAME" Enable -u -d FALSE -f "$CONF" 2>/dev/null || echo TRUE)"
            if [ "$ENABLED" != "TRUE" ]; then
                echo "$QPKG_NAME is disabled in App Center."
                exit 1
            fi
        fi
        if is_running; then
            echo "$QPKG_NAME is already running (PID $(cat "$PID_FILE"))."
            exit 0
        fi
        if [ ! -x "$NODE_BIN" ]; then
            echo "Missing executable $NODE_BIN"
            exit 1
        fi
        nohup "$NODE_BIN" >>"$LOG_FILE" 2>&1 &
        echo "$!" >"$PID_FILE"
        echo "Started $QPKG_NAME worker (PID $!, data=$STATE_DIR)."
        ;;

    stop)
        if ! is_running; then
            rm -f "$PID_FILE"
            echo "$QPKG_NAME is not running."
            exit 0
        fi
        pid="$(cat "$PID_FILE")"
        kill "$pid" 2>/dev/null || true
        i=0
        while [ "$i" -lt 20 ] && kill -0 "$pid" 2>/dev/null; do
            sleep 1
            i=$((i + 1))
        done
        if kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$PID_FILE"
        echo "Stopped $QPKG_NAME worker."
        ;;

    restart)
        "$0" stop
        "$0" start
        ;;

    status)
        if is_running; then
            echo "$QPKG_NAME running (PID $(cat "$PID_FILE"), data=$STATE_DIR)"
            exit 0
        else
            echo "$QPKG_NAME stopped"
            exit 3
        fi
        ;;

    verify)
        if [ -x "$CLI_BIN" ]; then
            exec "$CLI_BIN" --hw-verify
        else
            echo "Missing $CLI_BIN for --hw-verify"
            exit 1
        fi
        ;;

    *)
        echo "Usage: $0 {start|stop|restart|status|verify}"
        exit 1
        ;;
esac
