"""Control stage: PD baseline, universal ONNX RL motion tracker, and SuperMimic training."""

from .config import ControlConfig, ExecutionQualityThresholds, RLTrackerConfig, load_control_config
from .pd import JointPDController
from .rl_tracker import RLMotionTrackingController, RLPolicyMeta
from .supermimic_trainer import (
    MODEL_PRESETS,
    MotionDatasetEntry,
    SuperMimicTrainConfig,
    archive_rl_dataset_snapshot,
    build_training_mjcf_spec,
    check_explicit_pd_stability,
    compute_rl_action_scale,
    evaluate_supermimic_policy_gpu,
    export_trajectories_for_supermimic,
    export_universal_onnx,
    install_rl_checkpoint,
    load_archived_rl_configs,
    load_motion_dataset_from_archive,
    load_motion_dataset_from_batch,
    train_supermimic_policy,
)

__all__ = [
    "ControlConfig",
    "ExecutionQualityThresholds",
    "JointPDController",
    "MODEL_PRESETS",
    "MotionDatasetEntry",
    "RLMotionTrackingController",
    "RLPolicyMeta",
    "RLTrackerConfig",
    "SuperMimicTrainConfig",
    "archive_rl_dataset_snapshot",
    "build_training_mjcf_spec",
    "check_explicit_pd_stability",
    "compute_rl_action_scale",
    "evaluate_supermimic_policy_gpu",
    "export_trajectories_for_supermimic",
    "export_universal_onnx",
    "install_rl_checkpoint",
    "load_archived_rl_configs",
    "load_control_config",
    "load_motion_dataset_from_archive",
    "load_motion_dataset_from_batch",
    "train_supermimic_policy",
]
