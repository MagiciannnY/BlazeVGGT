# BlazeVGGT: 13x Faster VGGT at 2,000 Frames via Camera Token without Training

[![Paper PDF](https://img.shields.io/badge/arXiv-BlazeVGGT-red?logo=arxiv)](https://arxiv.org/abs/2610.29454)

[Shujun Yao\*](https://magiciannny.github.io), [Junhui Lin\*](https://kmp1001.github.io), [Congying Han](https://people.ucas.edu.cn/~hancy), [Tiande Guo](https://people.ucas.ac.cn/~tdguo), [Ziwen Liu](https://teacher.bupt.edu.cn/liuziwen/zh_CN/index/294942/list/index.htm), and [Bonan Li](https://people.ucas.ac.cn/~0073850)

## Overview

BlazeVGGT accelerates pretrained VGGT for long image sequences without additional training. In each enabled global-attention block, it builds a centered-cosine kernel from the current camera tokens and uses greedy determinantal point process (DPP) selection to choose the frames that supply keys and values. Every input frame still supplies queries and receives predictions. Selection starts with frame 0 and stops at the diversity threshold or KV frame cap.

## Environment Setup

Use Python 3.10 or later. For CUDA, install the PyTorch 2.3.1 and torchvision 0.18.1 builds for your environment. From the repository root, install the package in a dedicated environment. The Python import name is `vggt`.

```bash
python -m pip install -e .
```

For ScanNet evaluation, install the evaluation dependencies.

```bash
python -m pip install -e '.[eval]'
```

## Checkpoint

BlazeVGGT uses the pretrained VGGT tracker-fixed e20 checkpoint. Download [model_tracker_fixed_e20.pt](https://huggingface.co/facebook/VGGT_tracker_fixed/blob/main/model_tracker_fixed_e20.pt) and pass its local path via `--checkpoint` for custom image inference or `--ckpt_path` for ScanNet-50 evaluation.

## Inference on Custom Images

Pass RGB image paths in sequence order. The output `.pt` file stores CPU tensors in input order under the keys `extrinsic`, `intrinsic`, `depth`, and `depth_conf`. Camera extrinsics map world coordinates to camera coordinates, and intrinsics use the preprocessed image coordinates.

```bash
python demo_infer.py \
  --checkpoint /path/to/model_tracker_fixed_e20.pt \
  --output outputs/predictions.pt \
  /path/to/frame_0000.jpg /path/to/frame_0001.jpg /path/to/frame_0002.jpg
```

Load the saved predictions with PyTorch.

```python
import torch

predictions = torch.load("outputs/predictions.pt", map_location="cpu", weights_only=True)
```

Use `--no-dpp` to run the original global-attention path, or `--dpp-top-k` to change the KV frame cap. CUDA inference uses FP16.

## Evaluation on ScanNet-50

Set `--data_dir` to the directory containing the scene folders. Each scene folder must contain `color/` and `pose/` subdirectories. Set `--gt_ply_dir` to the scans directory containing `<scene>/<scene>_vh_clean_2.ply` for each scene.

```bash
python eval_scannet_dpp.py \
  --data_dir /path/to/scannet_50_images \
  --gt_ply_dir /path/to/scans \
  --ckpt_path /path/to/model_tracker_fixed_e20.pt \
  --output_path eval_results_dpp \
  --input_frame 300 --gpus 0 --dpp_debug
```

The evaluator uses [the ScanNet-50 scene list](eval/scannet_50.yaml) by default. Use `--dpp_debug` to save the selected frame indices and actual KV frame counts for each global-attention block.

## Acknowledgements

Thanks to these great repositories: [VGGT](https://github.com/facebookresearch/vggt), [FastVGGT](https://github.com/mystorm16/FastVGGT), [LiteVGGT](https://github.com/GarlicBa/LiteVGGT-repo), [VGG-T$^3$](https://github.com/nv-dvl/vgg-ttt), [StreamVGGT](https://github.com/wzzheng/StreamVGGT), [SparseVGGT](https://github.com/brianwang00001/sparse-vggt), [PAGE-4D](https://github.com/kaichen-z/PAGE4D) and many other inspiring works in the community.

## License

See the [License](LICENSE.txt) file for details about the license under which this code is made available.

## Citation

If you use BlazeVGGT in your research, please cite our paper.

```bibtex
@article{yao2026blazevggt,
  title = {BlazeVGGT: 13x Faster VGGT at 2,000 Frames via Camera Token without Training},
  author = {Yao, Shujun and Lin, Junhui and Han, Congying and Guo, Tiande and Liu, Ziwen and Li, Bonan},
  journal = {arXiv preprint arXiv:2610.29454},
  year = {2026}
}
```