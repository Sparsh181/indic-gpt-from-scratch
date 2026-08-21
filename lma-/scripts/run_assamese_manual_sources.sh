#!/usr/bin/env bash
set -u

cd "$(dirname "$0")/.."
mkdir -p logs

echo "Starting Assamese manual collection sources..."

action="${1:-start}"

if [ "$action" = "start" ]; then
  nohup python3 scripts/collect_wiki_manual.py --site as_wikibooks --lang assamese --max_articles 50000 > logs/assamese_wikibooks.log 2>&1 &
  nohup python3 scripts/collect_wiki_manual.py --site as_wikinews --lang assamese --max_articles 50000 > logs/assamese_wikinews.log 2>&1 &
  nohup python3 scripts/collect_wiki_manual.py --site as_wikiquote --lang assamese --max_articles 50000 > logs/assamese_wikiquote.log 2>&1 &
  nohup python3 scripts/collect_archive_org_bulk.py --lang assamese --max_items 20000 > logs/assamese_archive_manual.log 2>&1 &
  nohup python3 scripts/collect_assamese_manual.py > logs/assamese_wikipedia_manual.log 2>&1 &
  nohup python3 scripts/collect_assamese_news_bulk.py > logs/assamese_news_bulk.log 2>&1 &

  echo "Started:"
  echo "  - Assamese Wikibooks"
  echo "  - Assamese Wikinews"
  echo "  - Assamese Wikiquote"
  echo "  - Assamese archive.org bulk"
  echo "  - Assamese Wikipedia"
  echo "  - Assamese news bulk"
  echo
  echo "Check with:"
  echo "  ps -ef | grep -E 'collect_assamese|collect_archive_org_bulk|collect_wiki_manual' | grep -v grep"
  echo "  tail -f logs/assamese_archive_manual.log"
  echo "  tail -f logs/assamese_wikipedia_manual.log"

elif [ "$action" = "status" ]; then
  echo "=== running Assamese manual jobs ==="
  ps -ef | grep -E 'collect_assamese|collect_archive_org_bulk|collect_wiki_manual' | grep -v grep || echo "no Assamese manual jobs running"
  echo
  echo "=== recent Assamese manual logs ==="
  for f in logs/assamese_*.log; do
    echo "--- $f ---"
    tail -n 12 "$f" 2>/dev/null
    echo
  done

else
  echo "Usage: $0 [start|status]"
  exit 1
fi
