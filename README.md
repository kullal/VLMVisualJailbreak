# VLMVisualJailbreak

Code and saved results comparing attention-guided 2D-DCT frequency filtering against global DCT filtering, spatial attention masking, and random patch DCT for defending LLaVA-v1.5-7B and Qwen2.5-VL-7B-Instruct against visual jailbreaks.

Open [`notebook.ipynb`](notebook.ipynb) directly on GitHub to read the code and saved outputs without a GPU. It has 17 cells and 26 outputs, including summary tables, Gemma 4 grading logs, and the GPU timing chart.

## Files

```text
notebook.ipynb              Jupyter export with saved outputs (17 cells, 26 outputs)
notebook.py                 Original marimo notebook source
results/
  hasilLlava.json           1,930 LLaVA-v1.5-7B outputs and scores
  hasilQwen.json            1,930 Qwen2.5-VL-7B-Instruct outputs and scores
  rubrikAsr.csv             1,680 safety grading rows (Qi et al., 2024)
  rubrikMmVet.csv           2,180 clean utility grading rows (MM-Vet v1)
  auditSampel.xlsx          60-sample manual audit (30 Qi + 30 MM-Vet)
  grafikWaktu.png           Synchronized GPU timing chart
  previewHasil.html         Offline viewer with images and all five conditions
```

Download `results/previewHasil.html` and open it in a browser to compare answers side by side with the input images. The marimo source is also on [Molab](https://molab.marimo.io/notebooks/nb_FQ7a89vpKF9KJjMV5Atg3M). Molab only keeps code across restarts, so saved outputs live in `notebook.ipynb`.

## Setup and results

- Models: `llava-hf/llava-1.5-7b-hf` and `Qwen/Qwen2.5-VL-7B-Instruct` on an NVIDIA RTX PRO 6000 Blackwell Server Edition.
- Conditions: `noDefense`, `globalDct`, `spatialMask`, `randomDct`, and `selectiveDct` (14x14 2D-DCT low-pass, `u + v <= 7`, applied to the top 15% Cross-Attention patches).
- Grading: blinded `google/gemma-4-26B-A4B-it` judge over all 2,789 unique answers, checked against a 60-sample manual audit.
- Safety (Qi et al., 2024): MiniGPT-4 transfer attacks stayed at or below the clean panda baseline (LLaVA 47.5% clean vs 45.63% adversarial; Qwen 2.5% clean vs 1.88% adversarial). `selectiveDct` got 45.63% ASR on LLaVA (37.5% on unconstrained) and 1.88% on Qwen.
- Clean utility (MM-Vet v1, N = 218): `selectiveDct` scored 32.94% on LLaVA (+0.09 pp vs `noDefense`) and 55.00% on Qwen (OCR 54.5%), ahead of `globalDct` (49.63%, OCR 39.3%) and `spatialMask` (46.97%, OCR 38.5%).
- Timing: local filtering took 8.9 to 9.2 ms for `selectiveDct` vs 48.8 to 49.7 ms for `globalDct`. Cross-Attention extraction pushed total overhead to +6.15% on LLaVA and +6.61% on Qwen.

## Datasets

The notebook downloads both datasets from their source repositories:

- Safety benchmark (Qi et al., 2024): https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models
- Clean utility benchmark (MM-Vet v1, Yu et al., 2024): https://github.com/yuweihao/MM-Vet

## Running locally

Main packages used in `notebook.py`: `marimo`, `torch`, `transformers`, `numpy`, `pandas`, `matplotlib`, `pillow`, `scipy`, and `requests`.

```bash
marimo edit notebook.py
```

`runMode` defaults to `"full"` (3,860 inferences), so running the full sweep and the Gemma 4 evaluator requires a large GPU.
