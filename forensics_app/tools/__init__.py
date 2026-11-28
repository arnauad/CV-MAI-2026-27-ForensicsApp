"""Register course functionality here so it appears in the sidebar."""

from .channel_split import ChannelSplitTool
from .canny import CannyTool, EdgeVisualizationTool
from .channel_swap import ChannelSwapTool
from .clip_classification import ClipClassificationTool, WebcamClipClassificationTool
from .cnn_classification import CnnClassificationTool, FeatureProjectionTool
from .contrast_stretch import ContrastStretchTool
from .convolution import ConvolutionTool
from .corners import CornerDetectionTool
from .grayscale import GrayscaleTool
from .eigenfaces import EigenfacesTool, FaceRecognitionTool
from .face_detection import FaceDetectionTool, WebcamFaceDetectionTool
from .filters import GaussianTool, MedianTool, SobelTool, SharpenTool
from .histogram import HistogramTool
from .hog import HogTool
from .image_info import ImageInfoTool
from .image_lookup import ImageLookupTool
from .keypoints import KeypointDescriptorTool
from .masking import MaskingTool
from .matching import ImageMatchingTool
from .person_detection import PersonDetectionTool
from .registry import ToolRegistry
from .template_matching import CrossCorrelationTool, TemplateMatchingTool
from .unet_segmentation import UnetSegmentationTool
from .visual_words import CodebookTool, VisualWordClassificationTool, VisualWordHistogramTool
from .vit_classification import VitClassificationTool
from .yolo_detection import YoloDetectionTool


def build_tool_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ImageInfoTool(),
            GrayscaleTool(),
            ChannelSplitTool(),
            ChannelSwapTool(),
            MaskingTool(),
            HistogramTool(),
            ContrastStretchTool(),
            ConvolutionTool(),
            GaussianTool(),
            MedianTool(),
            SobelTool(),
            CannyTool(),
            EdgeVisualizationTool(),
            SharpenTool(),
            CrossCorrelationTool(),
            TemplateMatchingTool(),
            HogTool(),
            PersonDetectionTool(),
            CornerDetectionTool(),
            KeypointDescriptorTool(),
            ImageMatchingTool(),
            ImageLookupTool(),
            FaceDetectionTool(),
            WebcamFaceDetectionTool(),
            EigenfacesTool(),
            FaceRecognitionTool(),
            CodebookTool(),
            VisualWordHistogramTool(),
            VisualWordClassificationTool(),
            CnnClassificationTool(),
            FeatureProjectionTool(),
            YoloDetectionTool(),
            ClipClassificationTool(),
            WebcamClipClassificationTool(),
            VitClassificationTool(),
            UnetSegmentationTool(),
        ]
    )


__all__ = ["ToolRegistry", "build_tool_registry"]
