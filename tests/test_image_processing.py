import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load_image_processor(package):
    # Load the processor without importing the model and its optional dependencies.
    path = ROOT.joinpath(*package.split("."), "image_processing_vlm.py")
    spec = spec_from_file_location(f"{package}.image_processing_vlm", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VLMImageProcessor


class ImageProcessingTest(unittest.TestCase):
    def test_non_rgb_images_match_explicit_rgb_conversion(self):
        images = [
            Image.new("RGBA", (24, 24), (32, 64, 128, 192)),
            Image.new("L", (32, 24), 128),
        ]

        for package in ("janus.models", "janus.janusflow.models"):
            processor = load_image_processor(package)(image_size=32)
            for image in images:
                with self.subTest(package=package, mode=image.mode):
                    expected = processor([image.convert("RGB")]).pixel_values
                    actual = processor([image]).pixel_values

                    self.assertEqual(actual.shape, (1, 3, 32, 32))
                    torch.testing.assert_close(actual, expected)
