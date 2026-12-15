#!/bin/sh
# Double-click to start DriveCycle Studio on a Mac. Closing the browser window stops it.
cd "$(dirname "$0")" || exit 1
sh ./launch.sh "$@" || exit 1

# Close the Terminal window the double-click opened. A window with a login shell still running is the user's own.
if [ "$TERM_PROGRAM" = Apple_Terminal ] && this_tty=$(tty); then
  nohup sh -c 'sleep 1; osascript -e "tell application \"Terminal\" to close (every window whose (tty of selected tab is \"$0\") and (processes of selected tab does not contain \"login\"))"' "$this_tty" >/dev/null 2>&1 &
fi
