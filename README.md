# BRI-CNN: Estimating the Body Roundness Index from Body Silhouettes

Code for the paper *Estimating the Body Roundness Index from Standardised Body Silhouettes Without Body Weight: Development and Evaluation of Lightweight Convolutional Neural Networks* (Irijanti, Universitas Muhammadiyah Yogyakarta; manuscript submitted).

The models estimate the body roundness index (BRI) and a three-level risk class (low < 3.41, medium 3.41 to < 5.46, high ≥ 5.46) from frontal and lateral binary silhouettes plus height, without body weight.

## Data

| Dataset | Use | Access |
|---|---|---|
| BodyM (Ruiz et al., 2022) | Training and internal test (testA, testB) | Public, CC BY-NC 4.0: `aws s3 sync --no-sign-request s3://amazon-bodym/ bodym/` |
| HBW validation split (Choutas et al., 2022) | External stress test | Free registration at https://shapy.is.tue.mpg.de (file `HBW_low_resolution.zip`); non-commercial research licence |

No data are redistributed in this repository.

## Notebooks (run in order on Google Colab, T4 GPU)

| Notebook | Paper section | What it does |
|---|---|---|
| `notebooks/Langkah3_BodyM_BRI.ipynb` | 3.1, 3.2, 4.1 | Downloads BodyM, computes BRI labels and risk classes, data checks |
| `notebooks/Langkah4-5_Baseline_CNN_v2.ipynb` | 3.3–3.6, 4.2–4.6 | Preprocessing, baselines, MobileNetV3-Large / EfficientNet-B0 / ResNet50 training and evaluation |
| `notebooks/Langkah9-10_v3_Gambar_GradCAM_Ablation.ipynb` | 3.7, 3.8, 4.7 | Example figures, ablation (3 seeds for the full model), waist-then-formula model, extra baselines, robustness, Grad-CAM |
| `notebooks/Langkah11_Validasi_HBW_Augmentasi.ipynb` | 3.7, 3.9, 4.7, 4.8 | Boundary-augmented models, extreme height and occlusion tests, external test on HBW |

Intermediate results are cached in Google Drive (`Penelitian_BRI_cache`), so an interrupted session can be resumed.

## Analysis scripts

| Script | Paper section |
|---|---|
| `analysis/analisis.py` | 4.2–4.5: bootstrap CIs, Wilcoxon–Holm tests, Bland–Altman, ICC, CCC, subgroups |
| `analysis/analisis2.py` | 4.2–4.4: waist-equivalent error, TOST equivalence, regression-based limits of agreement, calibration, head agreement |
| `analysis/fig.py` | Figures 5–7 |
| `analysis_ablation_tests.py` | 4.7: paired tests between ablation variants |
| `analysis_screening.py` | 4.4, Table 7: sensitivity, specificity, PPV, NPV, AUC |

## Reproducibility

- Seeds: 42 for all main runs; 42, 1 and 2 for the full MobileNetV3 model.
- Training: AdamW (lr 3e-4, weight decay 1e-4), cosine schedule, batch 32, 25 epochs, mixed precision, ImageNet initialisation.
- Input: frontal | lateral silhouettes, each cropped, padded to 2:1 and resized to 256 × 128, concatenated to 256 × 256, plus standardised height.
- Software: see `requirements.txt` (versions used: Python 3.12, PyTorch 2.x, torchvision 0.2x on Colab, December 2026).

## Citation

> Irijanti, E. (2026). Estimating the body roundness index from standardised body silhouettes without body weight: Development and validation of lightweight convolutional neural networks. [Journal, volume, pages — to be added]

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences (BodyM: CC BY-NC 4.0; HBW: SHAPY non-commercial licence). Trained weights derived from BodyM are for non-commercial research use only.
