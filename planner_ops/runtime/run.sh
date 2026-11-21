#!/bin/sh
# Trusted launcher. Run on Linux/WSL with bubblewrap, libseccomp, and Python 3.
set -eu
test "$#" -eq 3
case "$3" in tick|request|submit|status|stop) ;; *) exit 64 ;; esac
runtime=$(/usr/bin/realpath -e -- "$(/usr/bin/dirname -- "$0")")
inbox=$(/usr/bin/realpath -e -- "$1")
state=$(/usr/bin/realpath -e -- "$2")
case "$state/" in "$inbox/"*|"$runtime/"*) exit 64 ;; esac
case "$inbox/" in "$state/"*|"$runtime/"*) exit 64 ;; esac
case "$runtime/" in "$state/"*|"$inbox/"*) exit 64 ;; esac
test -d "$state"
test -d "$inbox"
python=$(/usr/bin/realpath -e /usr/bin/python3)
version=$(/usr/bin/basename -- "$python")
set -- "$3"
if [ "$1" = stop ]; then
    exec /usr/bin/timeout --kill-after=2s 10s /usr/bin/bwrap \
        --unshare-all --unshare-user --disable-userns --die-with-parent --new-session --clearenv \
        --setenv LANG C.UTF-8 --setenv LC_ALL C.UTF-8 \
        --ro-bind "$python" "$python" --ro-bind "/usr/lib/$version" "/usr/lib/$version" \
        --ro-bind /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu \
        --symlink usr/lib/x86_64-linux-gnu /lib64 \
        --ro-bind "$runtime/planner.py" /planner.py --bind "$state" /state --chdir / \
        -- "$python" -I -S -B /planner.py stop
fi
test ! -L "$inbox/basis.json"
test -f "$inbox/basis.json"
answer=/dev/null
if [ "$1" = submit ]; then
    test ! -L "$inbox/answer.json"
    test -f "$inbox/answer.json"
    answer=$inbox/answer.json
fi
# No shell, official tree, package checkout, procfs, or network is mounted.
# With process creation prohibited, RLIMIT_CPU bounds this entire Python calculation.
exec /usr/bin/timeout --kill-after=2s 10s /usr/bin/prlimit \
    --cpu=2:3 --as=201326592:201326592 --fsize=7000000:7000000 --nofile=128:128 \
    /usr/bin/bwrap --unshare-all --unshare-user --disable-userns --die-with-parent --new-session --clearenv \
    --setenv LANG C.UTF-8 --setenv LC_ALL C.UTF-8 \
    --ro-bind "$python" "$python" --ro-bind "/usr/lib/$version" "/usr/lib/$version" \
    --ro-bind /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu \
    --symlink usr/lib/x86_64-linux-gnu /lib64 \
    --ro-bind "$runtime/planner.py" /planner.py \
    --ro-bind "$inbox/basis.json" /input/basis.json \
    --ro-bind "$answer" /input/answer.json --bind "$state" /state --chdir / \
    -- "$python" -I -S -B /planner.py "$1"
