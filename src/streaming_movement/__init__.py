"""Real-time causal streaming human-to-humanoid imitation package.

Offline video-to-movement pipelines remain in ``video_to_movement``.
"""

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
from .observability import (
    CausalObservabilityTracker,
    SMPL24_LR_SWAP,
    assemble_smpl24_conf,
    frustum_observability,
)
from .retargeter import CausalKinodynamicRetargeter, CausalRetargetConfig, CausalStepOutput
from .vision import MediaPipePoseFrontend, MediaPipeVariant, VisionFrameResult, resolve_mediapipe_model_path

__all__ = [
    "__version__",
    "AdaptiveJointCriticallyDampedFilter",
    "AnisotropicCoherenceOneEuro",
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
    "MediaPipePoseFrontend",
    "MediaPipeVariant",
    "OneEuroFilter",
    "SMPL24_LR_SWAP",
    "SonicRefFrame",
    "StreamingSonicPolicy",
    "VisionFrameResult",
    "ZeroLagAnisoHuberGate",
    "assemble_smpl24_conf",
    "build_streaming_filters",
    "frustum_observability",
    "resolve_mediapipe_model_path",
]
__version__ = "0.2.0"
