#!/usr/bin/env bash
# Prepare a GitHub-hosted x64 worker for the pinned native build.
set -euo pipefail

if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "The locked DREAMPlace build requires Linux x86_64." >&2
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ "${RUNNER_ENVIRONMENT:-}" == "github-hosted" && "${GITHUB_ACTIONS:-}" == "true" ]]; then
    # Reclaim space on this disposable VM for CUDA, PyTorch and native objects.
    df -h "$root"
    sudo rm -rf -- /usr/local/lib/android /usr/share/dotnet /opt/ghc /usr/local/.ghcup /opt/hostedtoolcache/CodeQL
    df -h "$root"
fi

command -v uv >/dev/null || { echo "Install uv before building DREAMPlace." >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
if ! command -v micromamba >/dev/null; then
    curl --fail --location --retry 3 --silent --show-error \
        https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.0.8-0.tar.bz2 \
        -o "$work/micromamba.tar.bz2"
    (cd "$work" && echo 'ea232c1fad624c7539370c22336b69fe7276fb6a5d461bcbdd923ceff06baeb6  micromamba.tar.bz2' | sha256sum -c -)
    tar -xjf "$work/micromamba.tar.bz2" -C "$work" bin/micromamba
    export PATH="$work/bin:$PATH"
fi

bash "$root/scripts/dreamplace/bootstrap.sh" all
df -h "$root"
