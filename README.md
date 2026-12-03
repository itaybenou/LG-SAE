<div align="center">

# **Local–Global Sparse Autoencoders for Multiscale Interpretability in Vision Models [NeurIPS'26]**

**[Itay Benou](https://itaybenou.github.io/)** · **[Tammy Riklin Raviv](https://bmic.bgu.ac.il/overview/prof-tammy-riklin-raviv/)**

### [Project Page](https://itaybenou.github.io/LG-SAE/) | [Paper](https://arxiv.org/abs/2611.36612) | [Concept Explorer](https://itaybenou.github.io/concept-explorer/)

</div>

https://github.com/user-attachments/assets/9929c906-9e99-44b2-b419-f39467e46941

## Installation

1. Clone the repository.
   ```bash
   git clone https://github.com/itaybenou/LG-SAE.git
   cd LG-SAE
   ```
2. Create an environment with Python 3.10 and PyTorch 2.1 or newer, with a matching torchvision build.
   ```bash
   conda create -n lg-sae python=3.10
   conda activate lg-sae
   ```
3. Install the remaining dependencies.
   ```bash
   pip install -r requirements.txt
   ```
4. Download the ImageNet training and validation sets and arrange each split as a torchvision `ImageFolder`: one subdirectory per synset, with the images inside it.
   ```text
   data/imagenet/
     train/
       n01440764/
         n01440764_18.JPEG
         ...
       n01443537/
         ...
     val/
       n01440764/
         ILSVRC2012_val_00000293.JPEG
         ...
       n01443537/
         ...
   ```
   `save_shards.py` and the naming scripts both read an `ImageFolder` root, so `imagenet/train` and `imagenet/val` are the directories passed as `--image_dir`.
5. **For the PartImageNet evaluation:** Download [`PartImageNet_Seg.zip`](https://huggingface.co/datasets/turkeyju/PartImageNet/blob/main/PartImageNet_Seg.zip), the semantic part segmentation release of [PartImageNet](https://github.com/TACJu/PartImageNet), and unzip it into `/data`.  The image id is the file name without its extension, and the label map of an image is `<image_id>.png`.
   ```text
   /data/PartImageNet/
     images/test/
       n01440764_1108.JPEG
       ...
     annotations/test/
       n01440764_1108.png
       n01440764_1108.json   (not used)
       ...
       test.json
   ```



## Usage

Paths below are placeholders. Config files hold the model and training hyperparameters, and every path is passed on the command line.

### Training LG-SAE

Training reads pre-extracted features, so run `save_shards.py` first. It writes aligned shards:

```text
<output_dir>/global/shard_00000.pt         (n, d_global)
<output_dir>/patch_tokens/shard_00000.pt   (n, T, d_local)
<output_dir>/idxs/shard_00000.pt
<output_dir>/labels/shard_00000.pt
<output_dir>/manifest.json
```

For example, for CLIP ViT-B/16 on the ImageNet training set:

```bash
python save_shards.py --config configs/shards/clip_vitb16.yaml \
    --image_dir /data/imagenet/train \
    --output_dir /data/features/clip_vitb16/train
```

For DINOv2 ViT-B/14, use `configs/shards/dinov2_vitb14.yaml`. On a new machine, set `hub_repo` in that file to `facebookresearch/dinov2` so `torch.hub` can download the backbone.

**Training:** The example below trains a BatchTopK configuration on top of CLIP backbone, as configured by `configs/train/clip_batchtopk.yaml`. 

```bash
python train_lg_sae.py --config configs/train/clip_batchtopk.yaml \
    --global_dir /data/features/clip_vitb16/train/global \
    --patch_dir /data/features/clip_vitb16/train/patch_tokens \
    --save_dir runs/clip_batchtopk \
    --device cuda:0
```



### Labeling LG-SAE features

Naming compares SAE codes with CLIP on a probing set. Extract that set with `save_shards.py` and `--shuffle false`, so row `i` is the `i`-th image of the `ImageFolder` in sorted order. The commands below use the ImageNet validation set.

Extract the validation features once:

```bash
python save_shards.py --config configs/shards/clip_vitb16.yaml \
    --image_dir /data/imagenet/val \
    --output_dir /data/features/clip_vitb16/val \
    --shuffle false
```

Label global features:

```bash
python describe_global_neurons.py --config configs/describe/global_clip.yaml \
    --activations none \
    --sae_checkpoint runs/clip_batchtopk/final.pt \
    --model_config runs/clip_batchtopk/config.json \
    --global_features /data/features/clip_vitb16/val/global \
    --sae_batch_size 64 \
    --image_dir /data/imagenet/val \
    --sample_stride 1 \
    --concept_set concept_sets/10k.txt \
    --output_dir runs/clip_batchtopk/describe_global
```

Label local features:  
`--dinoiser_ckpt` is the released [CLIP-DINOiser](https://github.com/wysoczanska/clip_dinoiser) file `checkpoints/last.pt`.

```bash
python describe_local_neurons.py --config configs/describe/local_dinoiser.yaml \
    --activations none \
    --sae_checkpoint runs/clip_batchtopk/final.pt \
    --model_config runs/clip_batchtopk/config.json \
    --patch_features /data/features/clip_vitb16/val/patch_tokens \
    --sae_batch_size 64 \
    --image_dir /data/imagenet/val \
    --sample_stride 10 \
    --concept_set concept_sets/20k.txt \
    --dinoiser_ckpt /data/clip_dinoiser/last.pt \
    --output_dir runs/clip_batchtopk/describe_local
```

For a DINOv2 SAE, extract the ImageNet validation features with `configs/shards/dinov2_vitb14.yaml` and `--shuffle false`, after the same `hub_repo` change as in training. Point `describe_global_neurons.py` at that run's `val/global` directory. Point `--patch_features` at the DINOv2 `val/patch_tokens` directory and pass `--image_size 256`, so the CLIP-DINOiser grid is 16×16.

### Compositional structure recovery on PartImageNet

Extract the test features with the same backbone and token layer used to train the SAE:

```bash
python extract_partimagenet_features.py --config configs/partimagenet/clip_vitb16.yaml \
    --image_dir /data/PartImageNet/images/test \
    --output_dir /data/features/clip_vitb16/partimagenet_test
```

**Evaluation:** `--freq_patch_file` is one patch-token shard of the SAE's training features. The frequency cap is measured on its first 1000 images (`freq_n_images`), so the shard must come from a shuffled extraction (`shuffle: true`, the `save_shards.py` default); an unshuffled shard starts with 1000 images of a single class.

```bash
python eval_partimagenet_composition.py --config configs/eval/partimagenet_composition.yaml \
    --checkpoint runs/clip_batchtopk/final.pt \
    --model_config runs/clip_batchtopk/config.json \
    --patch_tokens /data/features/clip_vitb16/partimagenet_test/patch_tokens.pt \
    --global_features /data/features/clip_vitb16/partimagenet_test/global.pt \
    --image_ids /data/features/clip_vitb16/partimagenet_test/image_ids.json \
    --labelmap_dir /data/PartImageNet/annotations/test \
    --ontology /data/PartImageNet/annotations/test/test.json \
    --freq_patch_file /data/features/clip_vitb16/train/patch_tokens/shard_00000.pt \
    --output_dir PartImageNet_composition_eval/clip_batchtopk
```

The precision, recall and F1 of the recovered (supercategory, part) edges are written to `<output_dir>/results.json`.

**DINOv2 SAE:** every feature file passed to the evaluation must come from the DINOv2 backbone, including `--freq_patch_file`. The commands below assume the DINOv2 training features were extracted to `/data/features/dinov2_vitb14/train` and the SAE was trained into `runs/dinov2_batchtopk`. Apply the same `hub_repo` change as in training to `configs/partimagenet/dinov2_vitb14.yaml`.

```bash
python extract_partimagenet_features.py --config configs/partimagenet/dinov2_vitb14.yaml \
    --image_dir /data/PartImageNet/images/test \
    --output_dir /data/features/dinov2_vitb14/partimagenet_test

python eval_partimagenet_composition.py --config configs/eval/partimagenet_composition.yaml \
    --checkpoint runs/dinov2_batchtopk/final.pt \
    --model_config runs/dinov2_batchtopk/config.json \
    --patch_tokens /data/features/dinov2_vitb14/partimagenet_test/patch_tokens.pt \
    --global_features /data/features/dinov2_vitb14/partimagenet_test/global.pt \
    --image_ids /data/features/dinov2_vitb14/partimagenet_test/image_ids.json \
    --labelmap_dir /data/PartImageNet/annotations/test \
    --ontology /data/PartImageNet/annotations/test/test.json \
    --freq_patch_file /data/features/dinov2_vitb14/train/patch_tokens/shard_00000.pt \
    --output_dir PartImageNet_composition_eval/dinov2_batchtopk
```

## Citation

```bibtex
@article{benou2026local,
  title={Local-Global Sparse Autoencoders for Multiscale Interpretability in Vision Models},
  author={Benou, Itay and Raviv, Tammy Riklin},
  journal={arXiv preprint arXiv:2611.36612},
  year={2026}
}
```

