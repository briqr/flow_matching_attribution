"""Image embeddings from the CLIP vision encoder."""

import torch
from torch.nn.functional import normalize


def load_clip_encoder(model_name, device):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    processor = CLIPImageProcessor.from_pretrained(model_name, use_fast=False)
    model = CLIPVisionModelWithProjection.from_pretrained(model_name)
    return processor, model.to(device).eval()


@torch.inference_mode()
def encode_clip_batch(images, processor, model, device):
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    return normalize(model(pixel_values=pixels).image_embeds.float(), dim=1).cpu()
