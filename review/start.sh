#!/usr/bin/env bash
# Start the V2 review tool and open it in the Windows browser (the Desktop shortcut "TSL review" runs this).
# - Already running? Just opens the page again.
# - Otherwise starts review/serve.py in this (minimized) window and opens the page when it is ready.
# - The window closes by itself when you click Exit… -> Close the review tool in the page.
H="$HOME/tsl-one-s-v2"
PY="$HOME/miniconda3/envs/video_trim_gpu/bin/python"
URL="http://localhost:8765"

open_page() { (cd /mnt/c && cmd.exe /c start "" "$URL" >/dev/null 2>&1); }

if curl -s -m 2 "$URL/api/after_review" >/dev/null; then
  echo "The review tool is already running; opening the page."
  open_page
  exit 0
fi

echo "Starting the TSL V2 review tool..."
echo "Keep this window open while you review (it can stay minimized)."
echo "To finish: click Exit... in the page. This window then closes by itself."
echo
cd "$H" || { echo "Folder $H not found"; read -r -p "Press Enter to close"; exit 1; }
( for i in $(seq 1 60); do
    sleep 1
    if curl -s -m 2 "$URL/api/after_review" >/dev/null; then open_page; exit 0; fi
  done
  echo "The review tool did not start within 60 s; see the messages above." ) &
"$PY" review/serve.py 2>&1 | tee -a work/review_server.log
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo
  echo "The review tool stopped with an error (code $rc). The messages above say why."
  read -r -p "Press Enter to close this window"
fi
