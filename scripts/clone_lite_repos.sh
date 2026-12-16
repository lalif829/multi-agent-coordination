#!/usr/bin/env bash
# Clone the 12 SWE-bench Lite repositories into $REPO_DIR (default tmp/repos) as
# swe-bench_<owner>__<name>, the layout localization/util/benchmark/git_repo_manager.py looks for.
# Full clones (~1.8 GB), because instances check out many different base commits.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO_DIR="${REPO_DIR:-tmp/repos}"
mkdir -p "$REPO_DIR"

repos=$(python3 -c '
import json
data = json.load(open("moatless/benchmark/swebench_lite_all_evaluations.json"))
print("\n".join(sorted({i["repo"] for i in data})))
')

for repo in $repos; do
    dest="$REPO_DIR/swe-bench_${repo/\//__}"
    if [ -d "$dest/.git" ]; then
        echo "exists: $dest"
        continue
    fi
    echo "cloning $repo -> $dest"
    git clone --quiet "https://github.com/$repo.git" "$dest"
done
