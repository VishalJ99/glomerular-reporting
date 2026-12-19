# Upstream model terms

We assume readers have access to the upstream models required for their chosen route. The [study downloads](https://huggingface.co/vj2212/glomerular-reporting/tree/main) do not grant access to gated models. Use the probes for non-commercial academic research and follow the providers’ attribution and access conditions. The repository’s MIT licence applies to project code, not these checkpoints.

## Reviewed boxes or crops

- **Winning probe**: [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z), [GloPath](https://github.com/jiangnansss/Code-for-GloPath) (request the preliminary `glopath_weight_0.pth` from its authors) and [CONCH](https://huggingface.co/MahmoodLab/CONCH). Stage them using the [three-encoder lock](../vision/encoders.template.json).
- **Report writer**: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) at the [recorded revision](../reporting/presets.json).
- **Other encoder comparisons**: [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), [Virchow2](https://huggingface.co/paige-ai/Virchow2), [H-optimus-1](https://huggingface.co/bioptimus/H-optimus-1), [MUSK](https://huggingface.co/xiangjx/musk) and [KEEP](https://huggingface.co/Astaxanthin/KEEP). See the [eight-encoder lock](../vision/encoders.all.template.json) and [experiment registry](../experiments/registry.json).

## Whole-slide detector

**Foreground gate:** The study used a logistic classifier on frozen [DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) features. The fitted general classifier is included; obtain the backbone separately. See [Meta’s DINOv3 licence](licenses/DINOv3-LICENSE.md).

The first-stage detector initializes its feature pyramid with the ConvNeXt-Base classifier pretrained on ImageNet-22K and fine-tuned on ImageNet-1K (384 pixels). The timm identifier is `convnext_base.fb_in22k_ft_in1k_384`. The study added a feature pyramid and glomerulus proposal heads and trained the model on glomerulus boxes. The supplied checkpoint is a tensor-only export of that trained first stage. The upstream model card credits the original authors and identifies the license as Apache 2.0. [Model card](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k_384) · [Upstream license](licenses/Apache-2.0.txt)

The second-stage classifier contains fine-tuned UNI2-h backbone weights. Its model card lists CC BY-NC-ND 4.0. Distribution of the fitted verifier needs separate permission. The release provides its implementation and a reviewed-box input for readers working without that checkpoint. [UNI2-h model card](https://huggingface.co/MahmoodLab/UNI2-h) · [License](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Request access individually through the UNI2-h model page with an institutional email. The [verifier training code](../vision/detector/train.py) optimizes the final four transformer blocks, final normalization and classifier. A copy of the base model does not contain those fitted parameters. See [training with your own labels](../vision/detector/TRAINING.md) or bypass detection with [reviewed boxes or crops](../vision/README.md).
