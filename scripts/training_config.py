"""Writes training_parameters.yaml (settings from microWakeWord's training notebook)."""

import os

import yaml

smoke = os.environ.get("SMOKE") == "1"
steps = int(os.environ["TRAINING_STEPS"])


def mmap_set(features_dir, sampling_weight, truth, truncation):
    return {
        "features_dir": features_dir,
        "sampling_weight": sampling_weight,
        "penalty_weight": 1.0,
        "truth": truth,
        "truncation_strategy": truncation,
        "type": "mmap",
    }


features = [
    mmap_set("generated_augmented_features", 2.0, True, "truncate_start"),
    # Similar phrases (other wake words, parts of this one): must not trigger
    mmap_set("generated_negative_features", 3.0, False, "truncate_start"),
    mmap_set("negative_datasets/dinner_party", 10.0, False, "random"),
    # Only used for validation and testing (false accepts per hour)
    mmap_set("negative_datasets/dinner_party_eval", 0.0, False, "split"),
]
if not smoke:
    features += [
        mmap_set("negative_datasets/speech", 10.0, False, "random"),
        mmap_set("negative_datasets/no_speech", 5.0, False, "random"),
    ]

config = {
    "window_step_ms": 10,
    "train_dir": "trained_models/wakeword",
    "features": features,
    "training_steps": [steps],
    "positive_class_weight": [1],
    "negative_class_weight": [20],
    "learning_rates": [0.001],
    "batch_size": 128,
    "time_mask_max_size": [0],
    "time_mask_count": [0],
    "freq_mask_max_size": [0],
    "freq_mask_count": [0],
    "eval_step_interval": min(500, max(100, steps // 3)),
    "clip_duration_ms": 1500,
    "target_minimization": 0.9,
    "minimization_metric": None,
    "maximization_metric": "average_viable_recall",
}

with open("training_parameters.yaml", "w") as f:
    yaml.dump(config, f)
print(yaml.dump(config))
