#!/usr/bin/env sh
# Re-push a Kaggle kernel every INTERVAL seconds while it is still QUEUED; stop once it runs or ends.
# Logs every attempt to data/requeue_log.txt.  Usage: sh scripts/kaggle_requeue.sh tribe_inference 1800
set -u
name="$1"; interval="${2:-1800}"; id="andriimazurchuk/cognicurve-$(echo "$name" | tr _ -)"
cd "$(dirname "$0")/.."
log=data/requeue_log.txt
status() { PYTHONIOENCODING=utf-8 uvx -q --with six kaggle kernels status "$id" 2>&1 | tail -1; }
while true; do
  s=$(status); echo "$(date '+%F %T') $s" | tee -a "$log"
  case "$s" in *QUEUED*) ;; *) echo "$(date '+%F %T') not queued any more -> stop requeue" | tee -a "$log"; break;; esac
  sleep "$interval"
  s=$(status)
  case "$s" in *QUEUED*)
    r=$(PYTHONIOENCODING=utf-8 uvx -q --with six kaggle kernels push -p "kaggle/$name" --accelerator NvidiaTeslaT4 2>&1 | tail -1)
    echo "$(date '+%F %T') requeued: $r" | tee -a "$log";;
  esac
done
