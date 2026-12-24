#!/bin/sh
# Builds both WebAssembly packages and fetches the demo's HDF5 library (run from anywhere):
#   pkg/          single-threaded CPU + WebGPU, runs on any page;
#   pkg-threads/  CPU on Web Workers (rayon) + WebGPU, needs a cross-origin-isolated page
#                 (COOP: same-origin, COEP: require-corp; `serve.py` sets both).
# Needs wasm-pack, npm and, for pkg-threads, the nightly `rust-src` component (std is rebuilt with atomics).
# `--no-threads` skips pkg-threads/ (e.g. for GitHub Pages, which cannot send the COOP / COEP
# headers that the threaded build needs; the demo then runs the CPU on one thread).
set -e
cd "$(dirname "$0")"
THREADS=1
[ "$1" = "--no-threads" ] && THREADS=0
rm -rf pkg pkg-threads   # wasm-pack does not remove files of earlier builds
wasm-pack build --release --target web --out-dir pkg
if [ "$THREADS" = 1 ]; then
# Shared memory must be requested from the linker explicitly: `+atomics` alone left the memory
# unshared (a "DataCloneError: WebAssembly.Memory object could not be cloned" when the workers
# start). Flags as in wasm-bindgen-rayon's setup; max memory 4 GiB (the wasm32 limit).
THREAD_FLAGS='-C target-feature=+atomics,+bulk-memory,+mutable-globals'
for a in --shared-memory --max-memory=4294967296 --import-memory --export=__wasm_init_tls --export=__tls_size --export=__tls_align --export=__tls_base; do
  THREAD_FLAGS="$THREAD_FLAGS -C link-arg=$a"
done
RUSTFLAGS="$THREAD_FLAGS" \
  wasm-pack build --release --target web --out-dir pkg-threads -- --features threads -Z build-std=panic_abort,std
# wasm-bindgen-rayon's workers import the package as `../../..`, the *directory* pkg-threads/,
# which only a bundler resolves (to the package's entry); a static server returns a listing and
# the thread pool never starts. Point it at the entry file, so pkg-threads/ works unbundled.
sed -i.bak "s|import('../../..')|import('../../../insar_phase_filter.js')|" pkg-threads/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js
rm -f pkg-threads/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js.bak
grep -q "import('../../../insar_phase_filter.js')" pkg-threads/snippets/wasm-bindgen-rayon-*/src/workerHelpers.js
# npm: one name per package, so the threaded build is published as <name>-threads
sed -i.bak 's|"name": "insar-phase-filter-wasm"|"name": "insar-phase-filter-wasm-threads"|' pkg-threads/package.json
rm -f pkg-threads/package.json.bak
grep -q '"name": "insar-phase-filter-wasm-threads"' pkg-threads/package.json
fi
# LICENSING.md (MIT on request) in both npm packages: copied, and listed in package.json "files"
for p in pkg $([ "$THREADS" = 1 ] && echo pkg-threads); do
  cp LICENSING.md $p/
  node -e 'const f=process.argv[1], fs=require("fs"), j=JSON.parse(fs.readFileSync(f)); if(!j.files.includes("LICENSING.md")) j.files.push("LICENSING.md"); fs.writeFileSync(f, JSON.stringify(j, null, 2) + "\n")' $p/package.json
done
# h5wasm (HDF5 compiled to WebAssembly, NIST license) for the demo page, pinned and served from
# www/vendor/: the page loads nothing from other origins. npm verifies the package's integrity.
H5WASM=0.11.1
rm -rf www/vendor/h5wasm
mkdir -p www/vendor/h5wasm
tmp=$(mktemp -d)
(cd "$tmp" && npm pack --silent "h5wasm@$H5WASM" >/dev/null && tar -xzf "h5wasm-$H5WASM.tgz")
cp "$tmp"/package/dist/esm/hdf5_hl.js "$tmp"/package/dist/esm/hdf5_util.js "$tmp"/package/LICENSE.txt www/vendor/h5wasm/
rm -rf "$tmp"
echo "built pkg/$([ "$THREADS" = 1 ] && echo ", pkg-threads/") and www/vendor/h5wasm/; serve with: python3 serve.py"
