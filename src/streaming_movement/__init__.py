"""Real-time causal streaming human-to-humanoid imitation package.

Offline video-to-movement pipelines remain in ``video_to_movement``.
"""

from .camera_stream import (
    CameraFrame,
    LiveWebcamStream,
    SimulatedCameraConfig,
    SimulatedSkeletonCameraStream,
    SimulatedVideoCameraStream,
)
from .filters import (
    AdaptiveJointCriticallyDampedFilter,
    AnisotropicCoherenceOneEuro,
    FilterPreset,
    JointCriticallyDampedFilter,
    JointFilterConfig,
    OneEuroFilter,
    ZeroLagAnisoHuberGate,
    build_streaming_filters,
)
from .live_buffer import (
    ExtrapMode,
    LiveBufferConfig,
    LiveSonicReferenceBuffer,
    SonicRefFrame,
    StreamingSonicPolicy,
)
from .live_demo import run_live_demo
from .observability import (
    CausalObservabilityTracker,
    SMPL24_LR_SWAP,
    assemble_smpl24_conf,
    frustum_observability,
)
from .pipeline import (
    DEFAULT_STREAMING_PIPELINE_CONFIG,
    StreamingPipelineConfig,
    run_streaming_batch,
    run_streaming_pipeline,
)
from .retargeter import CausalKinodynamicRetargeter, CausalRetargetConfig, CausalStepOutput
from .vision import MediaPipePoseFrontend, MediaPipeVariant, VisionFrameResult, resolve_mediapipe_model_path

__all__ = [
    "__version__",
    "DEFAULT_STREAMING_PIPELINE_CONFIG",
    "AdaptiveJointCriticallyDampedFilter",
    "AnisotropicCoherenceOneEuro",
    "CameraFrame",
    "CausalKinodynamicRetargeter",
    "CausalObservabilityTracker",
    "CausalRetargetConfig",
    "CausalStepOutput",
    "ExtrapMode",
    "FilterPreset",
    "JointCriticallyDampedFilter",
    "JointFilterConfig",
    "LiveBufferConfig",
    "LiveSonicReferenceBuffer",
    "LiveWebcamStream",
    "MediaPipePoseFrontend",
    "MediaPipeVariant",
    "OneEuroFilter",
    "SMPL24_LR_SWAP",
    "SimulatedCameraConfig",
    "SimulatedSkeletonCameraStream",
    "SimulatedVideoCameraStream",
    "SonicRefFrame",
    "StreamingPipelineConfig",
    "StreamingSonicPolicy",
    "VisionFrameResult",
    "ZeroLagAnisoHuberGate",
    "assemble_smpl24_conf",
    "build_streaming_filters",
    "frustum_observability",
    "resolve_mediapipe_model_path",
    "run_live_demo",
    "run_streaming_batch",
    "run_streaming_pipeline",
]
__version__ = "0.3.0"
