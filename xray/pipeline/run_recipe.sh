#!/bin/bash
# 학습 방법 개선 실험 2차 (Kaggle T4×2, 세션 하나, 약 4~5시간). 검증 분할은 기존 실행과 같고(--split-seed 42), 8 epoch 그대로.
#   1차 결과: CNN drop path 0.2 → 과적합 사라지고 NIH +.0037 (seed 42 하나뿐) / ViT 16 epoch → 8 epoch 뒤 과적합, NIH −.0086
#   GPU 0  CNN drop path 0.2, seed 43  →  이어서 ViT drop path 0.2, seed 42 (CNN과 같은 값, ViT도 과적합이 줄어드는지)
#   GPU 1  CNN drop path 0.2, seed 44
#   → CNN drop path 개선이 seed를 바꿔도 유지되는지 (기존 seed 42·43·44와 짝지어 비교)
#
#   CODE=/kaggle/input/datasets/yoodeoksu/python-code
#   bash $CODE/run_recipe.sh
#
# 결과: /kaggle/working/xray_runs/<실행 이름>/ (train_log.json, preds_nih_test.csv, preds_chexpert_valid.csv)
CODE=$(cd "$(dirname "$0")" && pwd)
R=/kaggle/working/xray_runs
mkdir -p $R

# 데이터셋이 노트북에 연결됐는지 먼저 확인 (없으면 학습을 시작하지 않는다)
DATA=/kaggle/input/datasets/yoodeoksu/x-ray-224/xray224
if [ ! -f $DATA/chexpert_train_224.npy ]; then
  echo "데이터 없음: $DATA/chexpert_train_224.npy"
  echo "Add Input에서 x-ray-224 데이터셋을 연결하세요. 지금 연결된 입력:"
  find /kaggle/input -maxdepth 4 -name "*.npy" | head
  exit 1
fi

run() {
  gpu=$1; model=$2; seed=$3; name=$4; shift 4
  echo "[$(date +%H:%M)] GPU$gpu $name 학습 시작"
  CUDA_VISIBLE_DEVICES=$gpu python -u $CODE/train.py --model $model --seed $seed --split-seed 42 \
    --no-preload --workers 2 --out-dir $R "$@" > $R/train_$name.log 2>&1 || { echo "실패: $name (로그 $R/train_$name.log)"; return; }
  CUDA_VISIBLE_DEVICES=$gpu python -u $CODE/evaluate.py --ckpt $R/$name/best.pt --workers 2 \
    > $R/eval_$name.log 2>&1 || { echo "평가 실패: $name"; return; }
  rm -f $R/$name/last.pt
  echo "[$(date +%H:%M)] GPU$gpu $name 끝: $(grep -h '공통7' $R/eval_$name.log | tr -s ' ' | tr '\n' ' ')"
}

{ run 0 convnext_tiny 43 chexpert_convnext_tiny_f1_dp0.2_s43 --drop-path 0.2
  run 0 vit_small     42 chexpert_vit_small_f1_dp0.2_s42     --drop-path 0.2; } &
run 1 convnext_tiny 44 chexpert_convnext_tiny_f1_dp0.2_s44 --drop-path 0.2 &
wait
echo "모두 끝. Output에서 xray_runs를 내려받으세요."
