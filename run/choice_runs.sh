#!/usr/bin/env bash
# The training runs whose held-out scores chose the values of the entry (README, section 6; report, sections 4 and 6). Only the official training file is read.
# We ran them on two Tesla T4. The clock (--minutes) is part of the settings, so another card gives similar, not equal scores.
# Usage, from the folder of the README:  bash run/choice_runs.sh c1 | c2 | leave_one_language_out
# The scores.npz of a run then take the place of those in scores/ (same folder names) before src/choose_values.py.
set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
QWEN="--model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --mode lora"
MMBERT="--model jhu-clsp/mmBERT-base --revision c5955035435e2bf121cde7f3c8863ef52ff35d82 --mode full"
OUT=${OUT:-work/runs}

if [ "$1" = c1 ]; then      # generator 2 and the topics 0, 2, 0, 1 held out; src/earlier/t2_c1.py is the version of that evening
  CUDA_VISIBLE_DEVICES=1 python src/earlier/t2_c1.py $QWEN --window 768 --lr 1e-4 --micro 6144 --minutes 40 --out $OUT/c1_q &
  # XLM-R-large was a candidate that was not chosen
  CUDA_VISIBLE_DEVICES=0 python src/earlier/t2_c1.py --model FacebookAI/xlm-roberta-large --revision c23d21b0620b635a76227c604d44e43a9f0ee389 --mode full --window 512 --lr 1.5e-5 --micro 4096 --gc 0 --epochs 2 --minutes 24 --out $OUT/c1_x
  CUDA_VISIBLE_DEVICES=0 python src/earlier/t2_c1.py $MMBERT --window 768 --lr 4e-5 --micro 8192 --gc 0 --epochs 2 --minutes 18 --out $OUT/c1_m
  wait
elif [ "$1" = c2 ]; then      # generator 4 and the topics 1, 2, 3, 2 held out; plain recipe (0) and variety recipe (1)
  for v in 0 1; do (
    CUDA_VISIBLE_DEVICES=$v python src/earlier/t2_c2.py $QWEN --window 768 --lr 1e-4 --micro 6144 --gc 0 --minutes 40 --hold-gen 4 --hold-topic 1,2,3,2 --variety $v --out $OUT/c2_q$v
    CUDA_VISIBLE_DEVICES=$v python src/earlier/t2_c2.py $MMBERT --window 768 --lr 4e-5 --micro 8192 --gc 0 --epochs 2 --minutes 18 --hold-gen 4 --hold-topic 1,2,3,2 --views norm --variety $v --out $OUT/c2_m$v ) &
  done
  wait
elif [ "$1" = leave_one_language_out ]; then      # the first number is the language that is left out
  HELD="--window 768 --gc 0 --hold-gen 4 --hold-topic 1,2,3,2 --variety 0 --e-max 60"
  ( for l in 2 0 1 3; do CUDA_VISIBLE_DEVICES=0 python src/lolo.py $l $QWEN --lr 1e-4 --micro 6144 --minutes 8 --views raw,norm $HELD --out $OUT/lolo/q$l; done ) &
  for l in 2 0 1 3; do CUDA_VISIBLE_DEVICES=1 python src/lolo.py $l $MMBERT --lr 4e-5 --micro 8192 --epochs 2 --minutes 7 --views norm $HELD --out $OUT/lolo/m$l; done
  CUDA_VISIBLE_DEVICES=1 python src/zero.py Qwen/Qwen3-4B-Base 906bfd4b4dc7f14ee4320094d8b41684abff8539 $OUT/lolo/zero.npz      # numbers of an untrained general model, two candidates that were not chosen
  wait
else sed -n '2,6p' "$0"; exit 1; fi
