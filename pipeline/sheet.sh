#!/bin/bash
# sheet.sh OUT.jpg clip1 clip2 ...  -> per clip one row of 8 evenly spaced frames (labelled), rows stacked.
# Clips are read from the folder $TSLG.
TSLG=${TSLG:?set TSLG to the clip folder}
out=$1; shift; tmp=$(mktemp -d); inputs=(); i=0
for c in "$@"; do
  f=$TSLG/$c.mp4
  n=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$f")
  step=$(( n/8 > 0 ? n/8 : 1 ))
  ffmpeg -v error -y -i "$f" -vf "select='not(mod(n\,$step))',scale=136:176,tile=8x1,drawtext=text='$c ($n fr)':x=4:y=4:fontsize=18:fontcolor=yellow:box=1:boxcolor=black" -frames:v 1 $tmp/$(printf %03d $i).png
  inputs+=(-i $tmp/$(printf %03d $i).png); i=$((i+1))
done
if [ $i -eq 1 ]; then cp $tmp/000.png "${out%.jpg}.png"; ffmpeg -v error -y -i $tmp/000.png "$out"
else ffmpeg -v error -y "${inputs[@]}" -filter_complex "vstack=inputs=$i" -q:v 3 "$out"; fi
rm -rf $tmp
