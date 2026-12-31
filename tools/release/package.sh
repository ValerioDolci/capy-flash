#!/usr/bin/env bash
# Packages a release tarball from a Release build tree: package.sh <build-dir> <version> [out-dir]
# Contents: bin/{ninfer,ninfer-serve,ninfer-perplexity} (stripped), bin/{capy,capy-serve,capy-perplexity}
# (capy-flash names of the same programs: scripts that run them with lib/ on the library path),
# lib/libcudart.so.13 (the CUDA runtime the binaries link, redistributable), serve-flash-next.sh,
# serve-tp2.sh, serve-27b-16gb.sh, serve-qwen4-35b.sh, capy-serve-inkling2-mini.sh, serve-nemochonk-nano.sh,
# serve-muse-glimmer.sh, chat_templates/ (qwen3_8.jinja + LICENSE), README.md, LICENSE, NOTICE,
# third_party/ (the licences of the libraries the binaries contain), COMMIT, SHA256SUMS.
# The tarball is named after the target: linux x86_64, sm_120a, the distribution it was built on. COMMIT in the
# environment names the source's commit where there is no git checkout (the Dockerfile's `tarball` target).
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <build-dir> <version> [out-dir]" >&2; exit 2; }
build=$1; version=$2; out=${3:-dist}
here=$(cd "$(dirname "$0")" && pwd)
distro=$(. /etc/os-release && echo "${ID}${VERSION_ID}")
name="capy-flash-${version}-linux-x86_64-sm120a-${distro}"
stage="$out/$name"
rm -rf "$stage"; mkdir -p "$stage/bin" "$stage/lib"
for app in ninfer ninfer-serve ninfer-perplexity; do
  cp "$build/apps/$app" "$stage/bin/$app"
  strip --strip-unneeded "$stage/bin/$app"
  alias="$stage/bin/capy${app#ninfer}"
  printf '#!/bin/sh\n# capy-flash name of %s\nhere=$(cd "$(dirname "$0")" && pwd)\n' "$app" > "$alias"
  printf 'LD_LIBRARY_PATH="$here/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$here/%s" "$@"\n' "$app" >> "$alias"
  chmod 755 "$alias"
done
cudart=$(ldd "$build/apps/ninfer-serve" | awk '/libcudart\.so/ {print $3}')
[ -n "$cudart" ] || { echo "libcudart not found in ldd output" >&2; exit 1; }
cp -L "$cudart" "$stage/lib/$(basename "$cudart")"
cp "$here/serve-flash-next.sh" "$stage/serve-flash-next.sh"
cp "$here/serve-tp2.sh" "$stage/serve-tp2.sh"
cp "$here/serve-27b-16gb.sh" "$stage/serve-27b-16gb.sh"
cp "$here/serve-qwen4-35b.sh" "$stage/serve-qwen4-35b.sh"
cp "$here/capy-serve-inkling2-mini.sh" "$stage/capy-serve-inkling2-mini.sh"
cp "$here/serve-nemochonk-nano.sh" "$stage/serve-nemochonk-nano.sh"
cp "$here/serve-muse-glimmer.sh" "$stage/serve-muse-glimmer.sh"
cp "$here/README-release.md" "$stage/README.md"
cp "$here/../../LICENSE" "$here/../../NOTICE" "$stage/"
( cd "$here/../.." && find third_party -type f \( -iname '*license*' -o -iname 'notice*' \) -print0 | tar -cf - --null -T - ) | tar -C "$stage" -xf -
mkdir -p "$stage/chat_templates"
cp "$here/../chat_templates/qwen3_8.jinja" "$here/../chat_templates/LICENSE" "$stage/chat_templates/"
{ echo "version $version"; echo "commit ${COMMIT:-$(git -C "$here" rev-parse HEAD)}"; echo "built $(date -u +%Y-%m-%dT%H:%M:%SZ) on $distro"; } > "$stage/COMMIT"
( cd "$stage" && sha256sum bin/* lib/* serve-flash-next.sh serve-tp2.sh serve-27b-16gb.sh serve-qwen4-35b.sh capy-serve-inkling2-mini.sh serve-nemochonk-nano.sh serve-muse-glimmer.sh chat_templates/* README.md LICENSE NOTICE $(find third_party -type f | sort) COMMIT > SHA256SUMS )
tar -C "$out" -czf "$out/$name.tar.gz" "$name"
( cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256" )
echo "$out/$name.tar.gz"
