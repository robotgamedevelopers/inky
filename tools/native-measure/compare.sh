#!/bin/zsh
# compare.sh REF CAND...: refcmp (KL/top-1 on dumped rows) and summ.py (NLL/top-1 at every row) per fixture
cd ~/rowan-native; mkdir -p out/rows
ref=$1; shift
for c in "$@"; do
  echo "== $c vs $ref"
  for f in d8k tx0 tx1 tx2 pf-code pf-agent pf-long8k pf-long16k; do
    [[ -f out/$f.$ref.logits && -f out/$f.$c.logits ]] || continue
    bin/refcmp fx/$f out/$f.$ref.logits out/$f.$c.logits "$f:$c" out/rows/$f.$ref.$c.tsv | awk '{printf "%s", $1; for(i=2;i<=NF;i++) if ($i ~ /^(rows|kl_mean|kl_p99|kl_max|top1|dec_kl_mean|dec_kl_p99|pf_kl_mean|dec_top1)=/) printf " %s", $i; print ""}'
  done
  fx=(); for f in d8k tx0 tx1 tx2 pf-code pf-agent pf-long8k pf-long16k; do [[ -f out/$f.$ref.nll && -f out/$f.$c.nll ]] && fx+=$f; done
  python3 -I bin/summ.py $ref $c $fx
done
