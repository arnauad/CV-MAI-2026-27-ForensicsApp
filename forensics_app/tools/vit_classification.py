"""Lab 10: classify the open image with the ViT trained on CIFAR-100 in the Colab notebook."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog

import numpy as np
from PIL import Image

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult


# CLASS_NAMES = (
#     "apple aquarium_fish baby bear beaver bed bee beetle bicycle bottle bowl boy bridge bus butterfly camel can "
#     "castle caterpillar cattle chair chimpanzee clock cloud cockroach couch crab crocodile cup dinosaur dolphin "
#     "elephant flatfish forest fox girl hamster house kangaroo keyboard lamp lawn_mower leopard lion lizard lobster "
#     "man maple_tree motorcycle mountain mouse mushroom oak_tree orange orchid otter palm_tree pear pickup_truck "
#     "pine_tree plain plate poppy porcupine possum rabbit raccoon ray road rocket rose sea seal shark shrew skunk "
#     "skyscraper snail snake spider squirrel streetcar sunflower sweet_pepper table tank telephone television tiger "
#     "tractor train trout tulip turtle wardrobe whale willow_tree wolf woman worm"
# ).split()

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog",
  "horse", "ship", "truck"]


class VitClassificationTool(ForensicsTool):
    tool_id = "vit_classification"
    title = "ViT classification"
    category = "Lab 10"
    description = "Classify the open image with the ViT (CIFAR-100) exported from Colab."

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        folder = filedialog.askdirectory(parent=parent, title="Choose the extracted vit_cifar100 folder")
        if not folder:
            return None
        try:
            import tensorflow as tf
        except ModuleNotFoundError as error:
            raise RuntimeError("Install the dependencies from requirements.txt.") from error
        model = tf.saved_model.load(folder)
        # Same input as in the notebook: a 32x32 RGB image with pixels in [0, 255] (the model normalises itself)
        image = document.current.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
        logits = model.serve(np.asarray(image, dtype=np.float32)[np.newaxis])
        probabilities = tf.nn.softmax(logits)[0].numpy()
        top5 = probabilities.argsort()[::-1][:5]
        return ToolResult(
            message=f"ViT: {CLASS_NAMES[top5[0]]} ({probabilities[top5[0]]:.1%})",
            details={
                "Model": "ViT trained on CIFAR-100",
                **{f"Top {rank}": f"{CLASS_NAMES[i]} ({probabilities[i]:.1%})" for rank, i in enumerate(top5, 1)},
            },
        )
