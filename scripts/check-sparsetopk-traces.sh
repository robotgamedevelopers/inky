#!/usr/bin/env bash
# Bind production `src/blocks.rs` (`BlockPool`, `BlockTable`, `sparse_block_window_plan`,
# `select_sparse_topk_cpu`, `advance_contiguous_sketch_valid_len`, `sparse_sketch_byte_offset`,
# `on_slot_restored_from_spill`, `recompute_slot_sketch_cpu`, `WHT2_LM2_VAL`) to
# `specs/SparseTopk.tla` via `specs/SparseTopkTrace.tla`. Every planted mutation mutates
# production `src/blocks.rs` (zero mutations in `scripts/`). CPU-only: rustc and Java.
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
    local name=$1 expected=$2 old=$3 new=$4 dir=$work/$1 status
    mkdir "$dir"
    cp "$orig_blocks" "$dir/blocks.rs"
    cp "$orig_driver" "$dir/main.rs"
    python3 - "$orig_blocks" "$dir/blocks.rs" "$old" "$new" <<'PY'
import pathlib, sys
orig, dst, old, new = sys.argv[1:5]
s = pathlib.Path(orig).read_text()
if s.count(old) != 1:
    sys.stderr.write(f"ERROR: mutant target in src/blocks.rs not unique ({s.count(old)} matches)\n")
    sys.exit(1)
pathlib.Path(dst).write_text(s.replace(old, new, 1))
PY
    if cmp -s "$dir/blocks.rs" "$orig_blocks"; then
        echo "ERROR: $name changed nothing in src/blocks.rs" >&2
        return 1
    fi
    if ! cmp -s "$dir/main.rs" "$orig_driver"; then
        echo "ERROR: $name mutated scripts/sparsetopk-traces.rs instead of src/blocks.rs" >&2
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
    echo "$name (src/blocks.rs) rejected as required: Error: $expected" > "$dir/result"
}

names=() pids=()
start() { names+=("$1"); "${@:2}" & pids+=($!); }

start production check_production

# 1. Omitting sketch buffer clear in `BlockPool::take_unzeroed` (`src/blocks.rs`) leaves prior tenant sketch live -> ActionConforms
start stale-sketch-on-reuse check_mutant stale-sketch-on-reuse \
    'Action property ActionConforms is violated.' \
    '        if let Some(sk) = self.sketch_bytes_of_mut(i) {
            sk.fill(0);
        }
        if i < self.sketch_valid_len.len() {
            self.sketch_valid_len[i] = 0;
        }
        if i < self.sketch_epoch.len() {
            self.sketch_epoch[i] = self.sketch_epoch[i].wrapping_add(1);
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
start inverted-wht2-centroids check_mutant inverted-wht2-centroids \
    'Action property ActionConforms is violated.' \
    'pub const WHT2_LM2_VAL: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];' \
    'pub const WHT2_LM2_VAL: [f32; 4] = [1.5104176, 0.45278004, -0.45278004, -1.5104176];'

# 3. Omitting `valid_len` update in `BlockPool::recompute_slot_sketch_cpu` (`src/blocks.rs`) -> ActionConforms
start skip-spill-recompute check_mutant skip-spill-recompute \
    'Action property ActionConforms is violated.' \
    '        if i < self.sketch_valid_len.len() {
            self.sketch_valid_len[i] = valid_len as u8;
        }' \
    '        let _ = valid_len;'

# 4. Making `BlockPool::on_slot_restored_from_spill` (`src/blocks.rs`) a no-op on host restore -> ActionConforms
start noop-spill-restore-hook check_mutant noop-spill-restore-hook \
    'Action property ActionConforms is violated.' \
    '        if self.has_gpu_storage() {
            self.mark_slot_sketch_dirty(slot);
        } else {
            let _ = self.recompute_slot_sketch_cpu(slot);
        }' \
    '        let _ = slot;'

# 5. Off-by-one passthrough threshold in `sparse_block_window_plan` (`src/blocks.rs`) -> PassthroughExact
start off-by-one-passthrough check_mutant off-by-one-passthrough \
    'Invariant PassthroughExact is violated.' \
    '    if pos < budget_tokens || total_blocks <= budget_blocks {' \
    '    if total_blocks < budget_blocks {'

# 6. Bug #1 regression: advancing `sketch_valid_len` over unbuilt sub-blocks in `advance_contiguous_sketch_valid_len` (`src/blocks.rs`) -> ActionConforms
start mixed-batch-valid-jump check_mutant mixed-batch-valid-jump \
    'Action property ActionConforms is violated.' \
    '    if prev_valid >= sb_start {' \
    '    if true || prev_valid >= sb_start {'

# 7. Breaking equal-score ties descending instead of ascending in `select_sparse_topk_cpu` (`src/blocks.rs`) -> TopKOptimal
start descending-tie-break check_mutant descending-tie-break \
    'Invariant TopKOptimal is violated.' \
    '        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));' \
    '        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));'

# 8. Omitting ascending compaction in `select_sparse_topk_cpu` (`src/blocks.rs`) -> SelectedSortedUnique
start unsorted-compaction check_mutant unsorted-compaction \
    'Invariant SelectedSortedUnique is violated.' \
    '    sel.sort_unstable();' \
    '    sel.reverse();'

# 9. Dropping `* NKV` in `sparse_sketch_byte_offset` (`src/blocks.rs`) overlaps slot sketch slices -> SketchLayoutDisjoint
start overlapping-sketch-layout check_mutant overlapping-sketch-layout \
    'Invariant SketchLayoutDisjoint is violated.' \
    '        .and_then(|v| v.checked_add(pass_idx as u64))
        .and_then(|v| v.checked_mul(NKV as u64))
        .and_then(|v| v.checked_add(kv_head as u64))' \
    '        .and_then(|v| v.checked_add(pass_idx as u64))
        .and_then(|v| v.checked_mul(1))
        .and_then(|v| v.checked_add(kv_head as u64))'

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
echo "sparsetopk traces conform to SparseTopk.tla; all $(( ${#names[@]} - 1 )) src/blocks.rs mutations rejected."
