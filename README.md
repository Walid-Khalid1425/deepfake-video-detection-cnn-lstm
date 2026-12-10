# DeepFake Video Detection with a CNN-LSTM Hybrid (Celeb-DF v2)

Team project (7 members) for ARTI 502 Deep Learning at Imam Abdulrahman Bin Faisal University (IAU). Original repository: [AlwaleedOnaizan/CNN-LSTM](https://github.com/AlwaleedOnaizan/CNN-LSTM).

A spatial CNN (EfficientNet-B0, ImageNet pre-trained) encodes each face crop and an LSTM
models the temporal consistency of the sequence. The model is trained end-to-end and compared
against a CNN-only baseline (temporal average pooling), a CNN-BiLSTM and a CNN-GRU.

## My part: dataset, face extraction and data split

- Downloaded **Celeb-DF v2** (9.5 GB) and wrote the dataset statistics used in the report.
- **Face extraction** ([`src/extract_faces.py`](src/extract_faces.py)): 20 evenly spaced frames per video, **YuNet** face detector, square crop at 1.3× the face box (to keep the blending edge of fakes), resized to 224×224, saved as one `.npy` per video using 6 CPU processes. Frames with no face fall back to the nearest detected box.
- **Identity-disjoint split** ([`src/prepare_split.py`](src/prepare_split.py)): `GroupShuffleSplit` by person ID, so no face appears in both training and validation. The official 518 test videos are kept unchanged.

## Setup
```
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install opencv-python numpy pandas scikit-learn scipy matplotlib seaborn tqdm
```
Hardware used: NVIDIA RTX 3060 Ti (8 GB), Windows 11, Python 3.14, PyTorch 2.11 (CUDA 12.8).

Dataset: Celeb-DF (v2) extracted to `../archive/` (folders `Celeb-real`, `Celeb-synthesis`,
`YouTube-real` and `List_of_testing_videos.txt`). Face detector: YuNet ONNX model in `models/`.

## Reproduce
```
cd src
python prepare_split.py          # official test list + identity-disjoint train/val split
python extract_faces.py          # 20 uniformly sampled frames/video -> 224x224 face crops (.npy)
python hparam_search.py          # one-factor-at-a-time search on validation AUC + frames ablation
python run_final.py --epochs 8 --seeds 42 7 2024
python analyze.py                # tables (outputs/tables) and figures (outputs/figures)
python predict.py some_video.mp4 --ckpt ../outputs/checkpoints/final_cnn_lstm_s42.pt
```
All random seeds are fixed (default 42).

## Results (official Celeb-DF v2 test set, 518 videos)

| Model | Accuracy | AUC | F1 | EER | AUC over 3 seeds |
|---|---|---|---|---|---|
| CNN only (EfficientNet-B0, temporal avg.) | 95.17% | 0.9862 | 0.9634 | 6.03% | 0.9928 ± 0.0058 |
| **CNN-LSTM (proposed)** | **96.33%** | 0.9932 | **0.9721** | **3.58%** | 0.9927 ± 0.0013 |
| CNN-BiLSTM | 95.75% | **0.9941** | 0.9673 | 4.45% | – |
| CNN-GRU | 94.40% | 0.9910 | 0.9578 | 6.18% | – |

Single-run numbers are for seed 42. The differences between models are not statistically significant
(DeLong / McNemar p > 0.05). The CNN-LSTM was about 4x more stable across seeds than the CNN-only model.
Best hyper-parameters (validation AUC): CNN lr 3e-5, LSTM 256 units, 1 layer, dropout 0.3, T = 16 frames.

## Layout
```
src/            pipeline scripts (see "Reproduce")
models/         YuNet face detector (ONNX)
outputs/        metadata, per-run metrics & predictions, tables/, figures/
data/           cached face crops (not in git)
```

## Team

| Member | Part |
|---|---|
| Abdulaziz BinRuqush | Coordination, introduction, literature review, conclusion |
| **Waleed Al-Zahrani** | **Dataset, face extraction, data split** |
| Ahmed Alshehri | Frame sampling, augmentation, number-of-frames study |
| Abdulrahman Almokainzi | CNN-only baseline and repeated runs |
| Hassan Leskafi | CNN-LSTM model, training and error analysis |
| Meshari Albati | BiLSTM and GRU models, significance tests, comparison |
| Alwaleed Alonaizan | GitHub repository, tuning, evaluation and plots |
