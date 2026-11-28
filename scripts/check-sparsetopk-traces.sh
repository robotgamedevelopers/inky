#!/usr/bin/env bash
# Bind `src/blocks.rs` (`BlockPool`, `BlockTable`, `WHT-2bit` sketch builder & scorer,
# slot-reuse clearing, and SSD restore dirty-marking) to `specs/SparseTopk.tla` via
# `specs/SparseTopkTrace.tla`, and pin single-line mutations to the exact TLA+ property
# each violates. CPU-only: rustc and Java, no Cargo, Metal, or network.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${TLA2TOOLS_JAR:?set TLA2TOOLS_JAR to the pinned tla2tools.jar}"
jar=$(cd "$(dirname "$TLA2TOOLS_JAR")" && pwd)/$(basename "$TLA2TOOLS_JAR")
work=$(mktemp -d "${TMPDIR:-/tmp}/inky-sparsetopk.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

orig_blocks=$work/blocks.original
orig_driver=$work/driver.original
cp "$root/src/blocks.rs" "$orig_blocks"
cp "$root/scripts/sparsetopk-traces.rs" "$orig_driver"

run_trace() {
    local dir=$1 warn_flag=${2:-}
    cp "$root"/specs/{SparseTopk.tla,SparseTopkTrace.tla,SparseTopkTrace.cfg} "$dir/"
    : > "$dir/tlc.log"
    : > "$dir/walk.log"
    rustc --edition=2021 --cfg standalone_blocks $warn_flag -O \
        "$dir/main.rs" -o "$dir/generate" 2> "$dir/rustc.log" || { cat "$dir/rustc.log" >&2; return 1; }
    "$dir/generate" > "$dir/SparseTopkTraceData.tla" 2> "$dir/walk.log" || { cat "$dir/walk.log" >&2; return 1; }
    local tlc_extra=""
    if "${TLC_JAVA:-java}" -Djava.io.tmpdir="$dir" -cp "$jar" tlc2.TLC -h 2>&1 | grep -Fq -- '-noGenerateSpecTE'; then
        tlc_extra="-noGenerateSpecTE"
    fi
    (cd "$dir" && "${TLC_JAVA:-java}" -Djava.io.tmpdir="$dir" -Xmx2g -XX:+UseParallelGC -cp "$jar" tlc2.TLC \
        $tlc_extra -workers 1 -metadir "$dir/states" \
        -config SparseTopkTrace.cfg SparseTopkTrace.tla) > "$dir/tlc.log" 2>&1
}

check_production() {
    local dir=$work/production
    mkdir "$dir"
    cp "$orig_blocks" "$dir/blocks.rs"
    cp "$orig_driver" "$dir/main.rs"
    if ! run_trace "$dir" "-D warnings"; then cat "$dir/tlc.log" "$dir/walk.log" >&2; return 1; fi
    grep -Fq 'Model checking completed. No error has been found.' "$dir/tlc.log" || { cat "$dir/tlc.log" >&2; return 1; }
    { grep -Em1 '^[0-9,]+ states generated' "$dir/tlc.log"; cat "$dir/walk.log"; } > "$dir/result"
}

check_mutant() {
    local name=$1 target_kind=$2 expected=$3 old=$4 new=$5 dir=$work/$1 status src_orig dst_file
    mkdir "$dir"
    cp "$orig_blocks" "$dir/blocks.rs"
    cp "$orig_driver" "$dir/main.rs"
    if [[ $target_kind = blocks ]]; then
        src_orig=$orig_blocks
        dst_file=$dir/blocks.rs
    else
        src_orig=$orig_driver
        dst_file=$dir/main.rs
    fi
    python3 - "$src_orig" "$dst_file" "$old" "$new" <<'PY'
import pathlib, sys
orig, dst, old, new = sys.argv[1:5]
s = pathlib.Path(orig).read_text()
if s.count(old) != 1:
    sys.stderr.write(f"ERROR: mutant target not unique ({s.count(old)} matches)\n")
    sys.exit(1)
pathlib.Path(dst).write_text(s.replace(old, new, 1))
PY
    if cmp -s "$dst_file" "$src_orig"; then
        echo "ERROR: $name changed nothing" >&2
        return 1
    fi
    if run_trace "$dir"; then
        echo "ERROR: $name unexpectedly passed TLC trace checking" >&2
        return 1
    else
        status=$?
    fi
    if [[ $status != 12 && $status != 13 ]] || ! grep -Fxq "Error: $expected" "$dir/tlc.log"; then
        cat "$dir/tlc.log" "$dir/walk.log" >&2
        echo "ERROR: $name did not fail with pinned 'Error: $expected' (exit $status)" >&2
        return 1
    fi
    echo "$name rejected as required: Error: $expected" > "$dir/result"
}

names=() pids=()
start() { names+=("$1"); "${@:2}" & pids+=($!); }

start production check_production

# 1. Omitting sketch buffer clear in `BlockPool::take_unzeroed` leaves prior tenant sketch live -> ActionConforms on AppendBlock
start stale-sketch-on-reuse check_mutant stale-sketch-on-reuse blocks \
    'Action property ActionConforms is violated.' \
    '        if let Some(sk) = self.sketch_bytes_of_mut(i) {
            sk.fill(0);
        }
        if i < self.sketch_valid_len.len() {
            self.sketch_valid_len[i] = 0;
        }
        self.slots[i].bump_generation()?;
        self.slots[i].set_length(0)?;
        self.slots[i].unseal();
        if i < self.gpu_zero_pending.len() {
            self.gpu_zero_pending[i] = self.has_gpu_storage();
        }' \
    '        self.slots[i].bump_generation()?;
        self.slots[i].set_length(0)?;
        self.slots[i].unseal();
        if i < self.gpu_zero_pending.len() {
            self.gpu_zero_pending[i] = self.has_gpu_storage();
        }'

# 2. Inverting WHT-2bit Lloyd-Max reconstruction signs in `src/blocks.rs` corrupts sketch scores -> ActionConforms
start inverted-wht2-centroids check_mutant inverted-wht2-centroids blocks \
    'Action property ActionConforms is violated.' \
    'pub const WHT2_LM2_VAL: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];' \
    'pub const WHT2_LM2_VAL: [f32; 4] = [1.5104176, 0.45278004, -0.45278004, -1.5104176];'

# 3. Omitting `valid_len` update in `recompute_slot_sketch_cpu` after SSD spill restore -> SketchesFreshBeforeScore
start skip-spill-recompute check_mutant skip-spill-recompute blocks \
    'Invariant SketchesFreshBeforeScore is violated.' \
    '        if i < self.sketch_valid_len.len() {
            self.sketch_valid_len[i] = valid_len as u8;
        }' \
    '        let _ = valid_len;'

# 4. Off-by-one passthrough threshold (`<` instead of `<=`) runs sparse selection at `nblks == BudgetBlocks` -> PassthroughExact
start off-by-one-passthrough check_mutant off-by-one-passthrough driver \
    'Invariant PassthroughExact is violated.' \
    'if self.nblks <= budget_blocks {' \
    'if self.nblks < budget_blocks {'

failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        cat "$work/${names[$i]}/result"
    else
        echo "FAILED: ${names[$i]}" >&2
        failed=1
    fi
done
[[ $failed = 0 ]] || exit 1
echo "sparsetopk traces conform to SparseTopk.tla; all $(( ${#names[@]} - 1 )) pinned mutations rejected."
