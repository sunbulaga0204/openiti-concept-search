#!/usr/bin/env bash
# Build concept-search.mcpb from the package in ../../concept_search
# Needs: npm install -g @anthropic-ai/mcpb
set -euo pipefail
cd "$(dirname "$0")"
rm -rf src/concept_search
cp -r ../../concept_search src/concept_search
find src -name __pycache__ -type d -prune -exec rm -rf {} +
cp ../../LICENSE.md LICENSE.md
mcpb validate manifest.json
mcpb pack . ../../dist/concept-search.mcpb 2>&1 || { mkdir -p ../../dist; mcpb pack . ../../dist/concept-search.mcpb; }
rm -rf src/concept_search LICENSE.md
echo "built ../../dist/concept-search.mcpb"
