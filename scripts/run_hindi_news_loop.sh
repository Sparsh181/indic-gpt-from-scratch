#!/bin/bash
# Re-runs the Hindi news scraper every 10 minutes. Since it checkpoints
# already-fetched URLs, each run only processes genuinely new articles
# (RSS feeds refresh with new stories over time), so this steadily grows
# the corpus instead of re-doing work.
while true; do
    echo "=== Run at $(date) ==="
    python -u collect_hindi_news_bulk.py
    echo "=== Sleeping 10 min ==="
    sleep 600
done
