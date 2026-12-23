# ForensicsApp

A desktop app for image forensics, built during the Computer Vision course of the MSc in AI of FIB (UB, UPC, URV).
Open an image, pick a tool from the sidebar, and see the result next to its
measurements. Every step can be undone, and the result can be saved.

| Lab | Tools |
| --- | --- |
| 1–2 | Image info, grayscale, channels, masking, histogram, contrast |
| 3 | Convolution, Gaussian, median, Sobel, Canny, sharpening |
| 4 | Cross-correlation, template matching, HOG, person detection |
| 5 | Corners, ORB/SIFT keypoints, image matching and lookup |
| 6 | Face detection (image and webcam), eigenfaces, face recognition |
| 7 | Bag of visual words: codebook, histogram, classification |
| 8 | CNN classification, t-SNE/UMAP feature projection |
| 9 | YOLO object detection |
| 10 | CLIP zero-shot (image and webcam), ViT classification |
| 11 | U-Net food segmentation |

## Run it

Requires Python 3.11+ and Tkinter (on Ubuntu/Debian: `sudo apt install python3-tk`).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Run the tests with `python -m unittest discover -s tests`.

## What does not work straight after cloning

Datasets and trained models are too large for the repo, so `data/` is not
included. Labs 1–5 only need your own images. The rest need:

| Tool | What you need |
| --- | --- |
| Face detection | Nothing; the model downloads on first use |
| Eigenfaces, face recognition | Run *Eigenfaces* first; it downloads the LFW faces into the folder you choose |
| Visual words | A folder with one subfolder of `.jpg` images per class; run *Codebook construction* first |
| CNN, feature projection | Files exported by `notebooks/image_classification_using_cnn.ipynb` |
| YOLO | Any YOLO `.pt` file, such as `yolo11n.pt`, or one trained with `notebooks/object_detection_with_YOLO.ipynb` |
| CLIP | [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) in `data/Set10_materials/clip-vit-base-patch32/` |
| ViT | A trained model folder (not included, nor is its notebook) |
| U-Net | `unet_food.pt` and `unet_classes.pt` in `data/Set11_materials/` (not included, nor is their notebook) |
