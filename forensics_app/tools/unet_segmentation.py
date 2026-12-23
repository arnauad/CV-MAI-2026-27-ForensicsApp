"""Lab 11: segment tray images with the U-Nets trained in data/Set11_materials/unet_tray_food_segmentation.ipynb."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from forensics_app.core import ImageDocument
from .base import ForensicsTool, ToolResult

# The two models saved by the notebook (1 output = food vs. no food, 43 outputs = all the classes)
MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "Set11_materials"
MODELS = {"Food vs. no food": "unet_food.pt", "All 43 classes": "unet_classes.pt"}

H, W = 128, 208   # input size used in the notebook
FIRST_FOOD = 5    # mask classes 0-4 are not food (background, tray, cutlery, form, straw)
CLASS_NAMES = ['background','tray','cutlery','form','straw','meatball','beef','roastlamb',
               'beeftomatocasserole','ham','bean','cucumber','leaf','tomato','boiledrice',
               'beefmexicanmeatballs','spinachandpumpkinrisotto','bakedfish','gravy','zucchini',
               'carrot','broccoli','pumpkin','celery','sandwich','sidesalad','tartaresauce',
               'jacketpotato','creamedpotato','bread','margarine','soup','apple','cannedfruit',
               'milk','vanillayogurt','jelly','custard','lemonsponge','juice','applejuice',
               'orangejuice','water']


class UnetSegmentationTool(ForensicsTool):
    tool_id = "unet_segmentation"
    title = "U-Net segmentation"
    category = "Lab 11"
    description = (
        "Segment the image with the U-Net from the notebook: food vs. no food, or all 43 classes. "
        "Open an image from TrayDataset/XTest (or XTrain) to also see its ground truth and the Dice."
    )

    def run(self, parent: tk.Misc, document: ImageDocument) -> ToolResult | None:
        assert document.current is not None
        choice = ask_model(parent)
        if choice is None:
            return None
        model_path = MODEL_DIR / MODELS[choice]
        if not model_path.exists():
            raise RuntimeError(f"{model_path} not found. Save it from the notebook first.")
        try:
            import torch
            from .unet_model import UNet
        except ModuleNotFoundError as error:
            raise RuntimeError("Install the dependencies from requirements.txt.") from error

        weights = torch.load(model_path, map_location="cpu")
        num_classes = weights["head.weight"].shape[0]   # 1 or 43
        model = UNet(out_ch=num_classes)
        model.load_state_dict(weights)
        model.eval()

        # Same preprocessing as in the notebook: resize to 128x208, pixels in [0, 1], shape (1, 3, H, W)
        image = document.current.convert("RGB")
        small = np.array(image.resize((W, H), Image.Resampling.BILINEAR))
        x = torch.from_numpy(small).permute(2, 0, 1).float().div(255).unsqueeze(0)
        with torch.no_grad():
            logits = model(x)[0]
        if num_classes == 1:
            prediction = (torch.sigmoid(logits[0]) > 0.5).numpy().astype(np.uint8)   # 1 = food
        else:
            prediction = logits.argmax(dim=0).numpy().astype(np.uint8)              # class index
        # Back to the size of the open image (NEAREST does not invent new class values)
        prediction = np.asarray(Image.fromarray(prediction).resize(image.size, Image.Resampling.NEAREST))

        details = {"Model": f"{choice} ({model_path.name})"}
        ground_truth = read_mask(document.path, image.size)
        if ground_truth is None:
            output = side_by_side([("Image", image), ("Prediction", mask_image(prediction, num_classes))])
            details["Ground truth"] = "not found (open an image from TrayDataset/XTest)"
            return ToolResult(image=output, message="U-Net segmentation done.", details=details)

        if num_classes == 1:
            ground_truth = (ground_truth >= FIRST_FOOD).astype(np.uint8)
            score = dice(prediction == 1, ground_truth == 1)
            details["Predicted food pixels"] = f"{prediction.mean():.1%}"
            details["Ground-truth food pixels"] = f"{ground_truth.mean():.1%}"
            details["Dice"] = f"{score:.3f}"
        else:
            # Dice of every class that appears in the prediction or the ground truth, then the mean
            per_class = {c: dice(prediction == c, ground_truth == c)
                         for c in np.union1d(np.unique(prediction), np.unique(ground_truth))}
            score = float(np.mean(list(per_class.values())))
            details["Mean Dice"] = f"{score:.3f}"
            for c, value in per_class.items():
                details[f"  {CLASS_NAMES[c]}"] = f"{value:.3f}"

        output = side_by_side([
            ("Image", image),
            ("Ground truth", mask_image(ground_truth, num_classes)),
            (f"Prediction  Dice = {score:.3f}", mask_image(prediction, num_classes)),
        ])
        return ToolResult(image=output, message=f"U-Net ({choice}): Dice = {score:.3f}", details=details)


def ask_model(parent: tk.Misc) -> str | None:
    """Small window with one button per model; returns the chosen name or None if closed."""
    window = tk.Toplevel(parent)
    window.title("U-Net segmentation")
    choice = tk.StringVar()
    body = ttk.Frame(window, padding=12)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="Which U-Net do you want to use?").pack(anchor="w", pady=(0, 8))
    for name in MODELS:
        ttk.Button(body, text=name, width=25,
                   command=lambda name=name: (choice.set(name), window.destroy())).pack(fill="x", pady=2)
    window.grab_set()
    parent.wait_window(window)
    return choice.get() or None


def read_mask(image_path: Path | None, size: tuple[int, int]) -> np.ndarray | None:
    """Ground truth of a dataset image (.../XTest/a.jpg -> .../yTest/a.png) as class indices 0..42."""
    if image_path is None or not image_path.parent.name.startswith("X"):
        return None
    mask_path = image_path.parent.parent / ("y" + image_path.parent.name[1:]) / f"{image_path.stem}.png"
    if not mask_path.exists():
        return None
    mask = Image.open(mask_path)
    if mask.mode == "RGB":   # the masks are saved with 3 identical channels
        mask = mask.getchannel(0)
    return np.asarray(mask.resize(size, Image.Resampling.NEAREST))


def dice(prediction: np.ndarray, ground_truth: np.ndarray, eps: float = 1e-6) -> float:
    """2 |P ∩ G| / (|P| + |G|) of two boolean masks, the same formula as dice_coef in the notebook."""
    intersection = np.logical_and(prediction, ground_truth).sum()
    return float((2 * intersection + eps) / (prediction.sum() + ground_truth.sum() + eps))


def mask_image(mask: np.ndarray, num_classes: int) -> Image.Image:
    """Food mask in black and white, or one colour per class (same colours as the notebook)."""
    if num_classes == 1:
        return Image.fromarray(mask * 255)
    from matplotlib import colormaps
    colors = (colormaps["nipy_spectral"](np.arange(len(CLASS_NAMES)) / (len(CLASS_NAMES) - 1))[:, :3] * 255)
    return Image.fromarray(colors.astype(np.uint8)[mask])


def side_by_side(panels: list[tuple[str, Image.Image]]) -> Image.Image:
    """Paste the panels next to each other with their title above."""
    width, height = panels[0][1].size
    bar = max(20, height // 12)
    output = Image.new("RGB", (width * len(panels), height + bar), "white")
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default(size=bar * 2 // 3)
    for i, (title, panel) in enumerate(panels):
        output.paste(panel.convert("RGB"), (i * width, bar))
        draw.text((i * width + 5, bar // 6), title, fill="black", font=font)
    return output
