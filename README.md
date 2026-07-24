<div align="center">
<h1>Live Interactive Training for Video Segmentation</h1>

<h2>CVPR 2026</h2>

<a href="https://arxiv.org/abs/2603.26929"><img src="https://img.shields.io/badge/arXiv-2603.26929-b31b1b" alt="arXiv"></a>
<a href="https://youngxinyu1802.github.io/projects/LIT/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>



[Xinyu Yang](https://youngxinyu1802.github.io/), [Haozheng Yu](https://haozheng-yu.github.io/), [Yihong Sun](https://yihongsun.github.io/), [Bharath Hariharan](https://www.cs.cornell.edu/~bharathh/), [Jennifer J. Sun](https://jenjsun.com/)

Cornell University
</div>

<img width="903" height="530" alt="image" src="https://github.com/user-attachments/assets/ece71465-cb97-42bc-aaa3-9e5ec0bf4752" />


## Overview

**LIT (Live Interactive Training)** is an online adaptation method for interactive video object segmentation built on top of [SAM 2](https://github.com/facebookresearch/sam2). Standard SAM 2 correction workflows apply user clicks frame-by-frame without updating the model, so mistakes tend to recur across the rest of the video. LIT instead treats each user correction as a training signal: as clicks come in, LIT fine-tunes lightweight LoRA adapters on the fly, so the model *keeps improving on the current video as it is being corrected*, reducing the number of corrections needed on later frames.

This repo provides:
- **LIT-LoRA mode**: online inference with on-the-fly LoRA adaptation from user correction clicks.
- **Baseline mode**: standard SAM 2 online inference with correction clicks but no adaptation, for comparison.
- An `online_eval.py` tool that simulates a user by sampling correction clicks from ground-truth masks.


## Installation

### Environment
```
conda create -n LIT python=3.10
conda activate LIT
conda install -c conda-forge ffmpeg
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .
pip install -e ".[notebooks]"
pip install pycocotools pandas
```
### Download Checkpoints
```
cd checkpoints && \
./download_ckpts.sh && \
cd ..
```

## Example Usage

`tools/online_eval.py` runs online video segmentation with simulated user corrections: at each step, correction clicks are sampled from the ground-truth mask (used as an oracle for the user) wherever the predicted mask disagrees with it beyond `--correct_threshold`. A small example video (`LIT_dataset/example/`) is included so you can try both modes immediately. The script can be run on datasets with similar structure.

### LIT-LoRA mode
```bash
python ./tools/online_eval.py \
  --sam2_cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --sam2_checkpoint ./checkpoints/sam2.1_hiera_large.pt \
  --base_video_dir ./LIT_dataset/example/JPEGImages \
  --input_mask_dir ./LIT_dataset/example/Annotations \
  --output_mask_dir ./results \
  --online_evaluation_unlimited \
  --correct_threshold 0.5 \
  --LIT_LoRA_mode
```

### Baseline (without LIT-LoRA mode)
```bash
python ./tools/online_eval.py \
  --sam2_cfg configs/sam2.1/sam2.1_hiera_l.yaml \
  --sam2_checkpoint ./checkpoints/sam2.1_hiera_large.pt \
  --base_video_dir ./LIT_dataset/example/JPEGImages \
  --input_mask_dir ./LIT_dataset/example/Annotations \
  --output_mask_dir ./results \
  --online_evaluation_unlimited \
  --correct_threshold 0.5
```

### Key arguments
| Argument | Description |
| --- | --- |
| `--LIT_LoRA_mode` | Enable on-the-fly LIT-LoRA adaptation from correction clicks (omit for the baseline). |
| `--correct_threshold` | IoU threshold below which a frame is corrected (default: `0.5`). |
| `--max_num_click_per_frame` | Max simulated correction clicks per frame (default: `3`). |
| `--training_epoch` | Number of LoRA fine-tuning epochs per correction (default: `40`). |
| `--online_evaluation_unlimited` | Allow unlimited correction passes over the video instead of a fixed `--num_pass`. |

Run `python ./tools/online_eval.py --help` for the full list of options.

---

This repo is built on top of [SAM 2](https://github.com/facebookresearch/sam2) by Meta AI. We thank the SAM 2 team for making their code and models publicly available.

# Citing
```bibtex
@inproceedings{yang2026live,
  title={Live Interactive Training for Video Segmentation},
  author={Yang, Xinyu and Yu, Haozheng and Sun, Yihong and Hariharan, Bharath and Sun, Jennifer J},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={39827--39837},
  year={2026}
}
```
