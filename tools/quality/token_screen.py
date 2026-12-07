#!/usr/bin/env python3
"""Offline quality diagnostics for native Inky check dumps and v2 turn records."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys


def tokens_for(stem, vocab):
    ids = []
    with Path(str(stem) + ".tokens").open(encoding="ascii") as source:
        for line_no, line in enumerate(source, 1):
            value = line.strip()
            if not value.isdecimal() or not 0 <= int(value) < vocab:
                raise ValueError(f"invalid input token at line {line_no}")
            ids.append(int(value))
    if not ids:
        raise ValueError("empty token prefix")
    return ids


def read_row(source, size):
    values = array("f")
    raw = source.read(size * 4)
    if values.itemsize != 4 or len(raw) != size * 4:
        raise ValueError("incomplete float32 logit row")
    values.frombytes(raw)
    if sys.byteorder == "big":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite logit in dump")
    return values


def compare(ref, candidate, vocab):
    if not 1 <= vocab <= 2**32:
        raise ValueError("vocabulary size outside u32 token range")
    ids = tokens_for(ref, vocab)
    if ids != tokens_for(candidate, vocab):
        raise ValueError("forced input token IDs differ")
    files = [Path(str(stem) + ".logits") for stem in (ref, candidate)]
    if files[0].samefile(files[1]):
        raise ValueError("reference and candidate must be distinct dumps")
    sizes = [path.stat().st_size for path in files]
    rows, trailing = divmod(sizes[0], vocab * 4)
    if sizes[0] != sizes[1] or trailing or not 1 <= rows <= len(ids):
        raise ValueError("dumps require equal coverage and complete, nonempty logit rows")
    first = len(ids) - rows
    mismatches, first_mismatch = 0, None
    total_kl, max_kl = 0., 0.
    with files[0].open("rb") as baseline, files[1].open("rb") as experiment:
        for pos in range(first, len(ids)):
            a, b = read_row(baseline, vocab), read_row(experiment, vocab)
            # Inky breaks tied logits by choosing the lowest token ID.
            a_id = max(range(vocab), key=a.__getitem__)
            b_id = max(range(vocab), key=b.__getitem__)
            if a_id != b_id:
                mismatches += 1
                if first_mismatch is None:
                    first_mismatch = dict(prefix_length=pos + 1, reference_id=a_id, candidate_id=b_id)
            # Full-vocabulary forward KL. Subtract maxima before normalizing to
            # retain precision for distributions with large common offsets.
            x, y = a[a_id], b[b_id]
            prob = [math.exp(z - x) for z in a]
            mass = math.fsum(prob)
            log_ratio = math.log(math.fsum(math.exp(z - y) for z in b)) - math.log(mass)
            kl = max(0., log_ratio + math.fsum(p * ((u - x) - (v - y)) for p, u, v in zip(prob, a, b)) / mass)
            total_kl += kl
            max_kl = max(max_kl, kl)
    # Summarize input identity without emitting any prefix token IDs.
    digest = hashlib.sha256()
    for token in ids:
        digest.update(token.to_bytes(4, "little"))
    return dict(prefix_ids_sha256=digest.hexdigest(), vocab_size=vocab,
                first_prefix_length=first + 1, last_prefix_length=len(ids),
                compared=rows, argmax_misses=mismatches, first_mismatch=first_mismatch,
                mean_forward_kl=total_kl / rows, max_forward_kl=max_kl)


def repeats(tokens, start=0):
    """First exact and approximate windows, ordered by earliest end then shortest period."""
    exact = near = None
    for p in range(1, min(512, len(tokens) // 4) + 1):
        span = max(256, 4 * p)
        comparisons = span - p
        wrong = 0
        # Once both witnesses exist, later ends cannot improve either result.
        limit = max(exact["end"], near["end"]) - start if exact and near else len(tokens)
        for i in range(p, limit):
            wrong += tokens[i] != tokens[i - p]
            if i >= span:
                wrong -= tokens[i - comparisons] != tokens[i - span]
            if i + 1 < span or wrong * 10 > comparisons:
                continue
            end = start + i + 1
            witness = dict(start=end - span, end=end, period=p, mismatched_pairs=wrong,
                           compared_pairs=comparisons)
            if near is None or end < near["end"]:
                near = witness
            if wrong == 0 and (exact is None or end < exact["end"]):
                exact = witness
                break
    return exact, near


def generation_report(path):
    rows = []
    unknown = 0
    with Path(path).open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"line {line_no}: expected record")
            output = obj.get("output")
            if obj.get("schema_version") != 2 or output is None:
                unknown += 1
                continue
            if not isinstance(output, dict):
                raise ValueError(f"line {line_no}: invalid output")
            ids = output.get("token_ids")
            if not isinstance(ids, list) or any(type(i) != int or not 0 <= i < 2**32 for i in ids):
                raise ValueError(f"line {line_no}: invalid generated token IDs")
            spans = output.get("server_inserted")
            if spans is None or not ids:
                unknown += 1
                continue
            if not isinstance(spans, list):
                raise ValueError(f"line {line_no}: invalid server-inserted spans")
            start, exact, near = 0, None, None
            eligible = False
            for cut_index, cut in enumerate([*spans, {"start": len(ids), "len": 0}]):
                if not isinstance(cut, dict):
                    raise ValueError(f"line {line_no}: invalid span")
                stop, n = cut.get("start"), cut.get("len")
                if (type(stop) != int or type(n) != int or not start <= stop <= len(ids)
                        or not 0 <= n <= len(ids) - stop or (cut_index < len(spans) and n == 0)):
                    raise ValueError(f"line {line_no}: invalid span bounds")
                eligible |= stop - start >= 256
                a, b = repeats(ids[start:stop], start)
                exact, near = exact or a, near or b
                start = stop + n
            rows.append(dict(line=line_no, generated_tokens=len(ids), eligible=eligible, exact=exact, near_or_exact=near))
    if not rows:
        raise ValueError("no scorable v2 generation records")
    return dict(scored=len(rows), eligible=sum(row["eligible"] for row in rows), unscorable=unknown, turns=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    parity = cmds.add_parser("compare", help="paired teacher-forced Inky check dumps")
    parity.add_argument("reference")
    parity.add_argument("candidate")
    parity.add_argument("--vocab", type=int, required=True)
    parity.add_argument("--require-argmax-parity", action="store_true",
                        help="exit 1 on any greedy mismatch, after reporting it")
    repeat = cmds.add_parser("repeats", help="inspect generated token IDs in native v2 JSONL")
    repeat.add_argument("records")
    args = parser.parse_args()
    try:
        report = (compare(args.reference, args.candidate, args.vocab) if args.command == "compare"
                  else generation_report(args.records))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"invalid screen input: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.command == "compare" and args.require_argmax_parity and report["argmax_misses"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
