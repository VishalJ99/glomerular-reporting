# Upstream model terms

The first-stage detector initializes its feature pyramid with the ConvNeXt-Base classifier pretrained on ImageNet-22K and fine-tuned on ImageNet-1K (384 pixels). The timm identifier is `convnext_base.fb_in22k_ft_in1k_384`. The study added a feature pyramid and glomerulus proposal heads and trained the model on glomerulus boxes. The supplied checkpoint is a tensor-only export of that trained first stage. The upstream model card credits the original authors and identifies the license as Apache 2.0. [Model card](https://huggingface.co/timm/convnext_base.fb_in22k_ft_in1k_384) · [Upstream license](licenses/Apache-2.0.txt)

The second-stage classifier contains fine-tuned UNI2-h backbone weights. Its model card lists CC BY-NC-ND 4.0. Distribution of the fitted verifier needs separate permission. The release provides its implementation and a reviewed-box input for readers working without that checkpoint. [UNI2-h model card](https://huggingface.co/MahmoodLab/UNI2-h) · [License](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Encoder weights and the Qwen writer come from their original publishers under their own access conditions. The vision lock records the exact encoder files used. The writer records its upstream revision in `reporting/presets.json`.
