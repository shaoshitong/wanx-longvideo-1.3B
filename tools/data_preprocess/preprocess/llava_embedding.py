import numpy as np
import torch
from llava.mm_utils import get_model_name_from_path
from llava.model.builder import load_pretrained_model
from PIL import Image


class LLaVAExtractor:
    def __init__(self, model_path):
        """
        Initialize LLaVA model for embedding extraction.

        Args:
            model_path (str): Path or name of the LLaVA model
        """
        model_name = get_model_name_from_path(model_path)
        # https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-gguf
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path=model_path, model_base=None, model_name=model_name, device="cuda", device_map="auto"
        )
        self.model = model
        self.image_processor = image_processor

    @torch.no_grad()
    def extract_features(self, image):
        """
        Extract LLaVA embeddings from an image.

        Args:
            image: Can be either:
                - PIL Image
                - numpy array (H, W, C) in uint8 format
                - path to image file

        Returns:
            np.ndarray: Image embeddings
        """
        # Handle different input types
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            raise ValueError("Input must be PIL Image, numpy array, or image path")

        # Process image
        image_tensor = self.image_processor.preprocess(image, return_tensors="pt")["pixel_values"]
        image_tensor = image_tensor.to(device=self.model.device, dtype=self.model.dtype)

        # Extract embeddings
        embeddings = self.model.encode_images(image_tensor)
        return embeddings.cpu().numpy()


def main():
    # test function

    extractor = LLaVAExtractor(
        model_path="/mnt/weka/hw_workspace/qy_workspace/video-dit/pretrained_weights/llava-llama-3-8b-v1_1-gguf"
    )
    # generate a random image``
    image = Image.new("RGB", (256, 256), color=(255, 255, 255))
    embeddings = extractor.extract_features(image)
    print(embeddings)


if __name__ == "__main__":
    main()
