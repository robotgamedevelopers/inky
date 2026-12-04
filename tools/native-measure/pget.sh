#!/bin/zsh
# pget.sh URL OUT SIZE [N]: download URL in N parallel ranges, concatenate to OUT
url=$1 out=$2 size=$3 n=${4:-8}
chunk=$(( (size + n - 1) / n ))
pids=()
for i in $(seq 0 $((n-1))); do
  a=$((i*chunk)); b=$(( (i+1)*chunk - 1 )); (( b >= size )) && b=$((size-1))
  ( for try in 1 2 3 4 5; do
      have=0; [[ -f $out.part$i ]] && have=$(stat -f %z $out.part$i)
      want=$((b-a+1)); (( have >= want )) && exit 0
      curl -sSL --retry 5 -r $((a+have))-$b $url >> $out.part$i
    done; exit 1 ) &
  pids+=$!
done
rc=0; for p in $pids; do wait $p || rc=1; done
(( rc )) && { echo "download failed"; exit 1; }
cat $(for i in $(seq 0 $((n-1))); do echo $out.part$i; done) > $out && rm -f $out.part*
echo "done $(stat -f %z $out)"
