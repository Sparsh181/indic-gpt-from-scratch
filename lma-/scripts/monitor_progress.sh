#!/bin/bash
while true; do
    echo "=== $(date) ===" >> progress_monitor.log
    wc -l ../assamese/raw/sangraha_verified_assamese.txt ../hindi/raw/sangraha_verified_hindi.txt >> progress_monitor.log 2>&1
    ps aux | grep collect_more_downloaded | grep -v grep >> progress_monitor.log
    echo "" >> progress_monitor.log
    sleep 300
done
