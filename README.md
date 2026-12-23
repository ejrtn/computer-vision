# Computer Vision

## [`xray/`](xray/README.md) — 흉부 X-ray 판독 보조 AI

CheXpert로 학습하고 NIH로 테스트. CNN(ConvNeXt-T)과 ViT(ViT-S/16)를 같은 조건으로 비교해
다른 병원에서 CNN이 조금 높고(+0.008, 기흉 +0.025), 질병마다 특정 위치의 작은 소견을 봐야 하는 특성에 맞아 CNN을 선택.
사전학습을 빼면 두 구조의 차이가 4.5배로 커지는 것도 확인. FastAPI 모델 서버와 웹을 분리한 데모.
drop path 0.2로 CNN의 과적합을 없애 NIH 평균 AUROC .7946 → .7987 (seed 3개 모두 개선), ViT도 .7856 → .7919 (seed 1개).
