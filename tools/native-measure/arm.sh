#!/bin/zsh
# arm.sh NAME MODEL FLAGS FIX...: inky refdump of each fixture (fx/FIX.{tokens,pos,meta}) under the shared GPU lock,
# one process per fixture. Writes out/FIX.NAME.{logits,nll,top,log}.
name=$1 model=$2 flags=$3; shift 3
I=~/rowan-native/inky/target/release/inky
cd ~/rowan-native
for f in "$@"; do
  o=out/$f.$name
  [[ -s $o.nll ]] && { echo "$(date +%H:%M) $f.$name: have it"; continue; }
  { date; pmset -g batt | head -1; } > $o.log
  INK_REFDUMP_OUT=$o INK_REFDUMP_NLL=$o.nll.tmp INK_REFDUMP_TOP=$o.top lockf -k ~/rowan-kv8dec/gpu.lock \
    nice -n 10 $I refdump -m $model --ref fx/$f ${=flags} >> $o.log 2>&1
  rc=$?; echo "EXIT $rc" >> $o.log; date >> $o.log
  [[ $rc == 0 && -s $o.nll.tmp ]] && mv $o.nll.tmp $o.nll
  echo "$(date +%H:%M) $f.$name exit $rc: $(grep refdump: $o.log | cut -c1-160)"
done
