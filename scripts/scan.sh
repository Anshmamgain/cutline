#!/usr/bin/env bash
# Run before every push. Fails on any secret, key or private name in the files or the git history.
#   bash scripts/scan.sh
# Private names to block go in .private-names (one per line). That file is git-ignored on purpose:
# a list of private names must never be committed.
set -euo pipefail
cd "$(dirname "$0")/.."
fail=0
echo "1/4 gitleaks: the files git would publish"
tree=$(mktemp -d)
git ls-files -co --exclude-standard | rsync -a --files-from=- . "$tree/"
gitleaks detect --no-git --source "$tree" --redact --no-banner -l warn || { echo "  FAIL: gitleaks found secrets in files"; fail=1; }
rm -rf "$tree"
echo "2/4 gitleaks: git history"
if git rev-parse HEAD >/dev/null 2>&1; then
  gitleaks detect --source . --redact --no-banner -l warn || { echo "  FAIL: gitleaks found secrets in history"; fail=1; }
fi
echo "3/4 private names (.private-names)"
if [ -s .private-names ]; then
  pattern=$(grep -v '^\s*$' .private-names | paste -sd'|' -)
  if git rev-parse HEAD >/dev/null 2>&1 && git log -p --all | grep -i -E "$pattern" >/dev/null; then
    echo "  FAIL: a private name is in the git history"; fail=1
  fi
  if git ls-files -co --exclude-standard | grep -v '^\.private-names$' | xargs grep -l -i -E "$pattern" 2>/dev/null; then
    echo "  FAIL: a private name is in the files above"; fail=1
  fi
else
  echo "  (no .private-names file, skipped)"
fi
echo "4/4 keys, AWS ids, emails"
files=$(git ls-files -co --exclude-standard | grep -v '^scripts/scan.sh$')
if echo "$files" | xargs grep -n -E "sk-ant-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16}|aws_secret_access_key|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|\b[0-9]{12}\b.*(account|arn)|arn:aws:[a-z0-9-]+:[a-z0-9-]*:[0-9]{12}" 2>/dev/null; then
  echo "  FAIL: a key or AWS account id"; fail=1
fi
if echo "$files" | grep -v '^data/demo/' | xargs grep -n -o -E "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}" 2>/dev/null | grep -v -E "noreply@|@example\.|git@github" ; then
  echo "  FAIL: an email address (check it is not personal)"; fail=1
fi
[ $fail -eq 0 ] && echo "scan clean" || { echo "scan FAILED"; exit 1; }
