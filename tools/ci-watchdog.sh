#!/usr/bin/env bash
# Run a command (CI's test step) with a time limit. If it is still running after MINUTES, show what
# is stuck before stopping it: every process under it, and on Linux each thread's stack (libtest
# names a test's thread after the test, so the stacks say which test hangs and where).
#
#   tools/ci-watchdog.sh MINUTES command args...
set -u
minutes=$1
shift
"$@" &
pid=$!
# Every process started under the command (only those are looked at or stopped).
descendants() {
    local kids
    kids=$(ps -eo pid=,ppid= | awk -v p="$1" '$2 == p { print $1 }')
    for k in $kids; do echo "$k"; descendants "$k"; done
}
deadline=$((SECONDS + minutes * 60))
while kill -0 "$pid" 2>/dev/null; do
    if [ "$SECONDS" -ge "$deadline" ]; then
        echo "::error::still running after $minutes minutes: showing what is stuck, then stopping"
        procs=$(descendants "$pid")
        for p in $procs; do ps -o pid=,etime=,args= -p "$p" 2>/dev/null | cut -c1-220; done
        if [ "$(uname)" = Linux ]; then
            command -v gdb >/dev/null || sudo apt-get install -y -qq gdb >/dev/null 2>&1 || true
            for p in $procs; do
                case "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" in *cargo\ test*|"") continue ;; esac
                echo "===== stacks of $p: $(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-200)"
                sudo gdb -p "$p" -batch -ex "info threads" -ex "thread apply all bt 25" 2>/dev/null | grep -vE "^\[New LWP|^warning:" | head -400
            done
        fi
        kill $procs "$pid" 2>/dev/null
        sleep 5
        kill -9 $procs 2>/dev/null
        exit 124
    fi
    sleep 10
done
wait "$pid"
