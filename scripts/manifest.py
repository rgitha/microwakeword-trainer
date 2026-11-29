"""Copies the model to out/ and writes its ESPHome manifest (micro_wake_word, version 2).

The probability cutoff is the lowest one whose false accepts per hour (on the
dinner_party_eval set) stay at or below max_false_accepts_per_hour: the highest recall
within that limit.
"""

import json
import os
import re
import shutil

name = os.environ["MODEL_NAME"]
max_faph = float(os.environ["MAX_FAPH"])
folder = "trained_models/wakeword/tflite_stream_state_internal_quant"
roc_path = os.path.join(folder, "tflite_streaming_roc.txt")

os.makedirs("out", exist_ok=True)
shutil.copy(os.path.join(folder, "stream_state_internal_quant.tflite"), f"out/{name}.tflite")
shutil.copy(roc_path, "out/test_results.txt")
for extra in ("training_parameters.yaml", "training.log"):
    if os.path.exists(extra):
        shutil.copy(extra, f"out/{extra}")

points = []
with open(roc_path) as f:
    for line in f:
        m = re.match(r"Cutoff ([\d.]+): frr=([\d.]+); faph=([\d.]+)", line)
        if m:
            points.append(tuple(float(x) for x in m.groups()))

ok = [p for p in points if p[2] <= max_faph]
if ok:
    cutoff, frr, faph = min(ok, key=lambda p: p[0])
else:
    cutoff, frr, faph = max(points, key=lambda p: p[0]) if points else (0.97, None, None)
    print(f"::warning::No cutoff reaches {max_faph} false accepts per hour")
cutoff = min(round(cutoff, 2), 0.99)

manifest = {
    "type": "micro",
    "wake_word": os.environ["WAKE_WORD"],
    "author": "rgitha",
    "website": "https://github.com/rgitha/microwakeword-trainer",
    "model": f"{name}.tflite",
    "trained_languages": ["en"],
    "version": 2,
    "micro": {
        "probability_cutoff": cutoff,
        "sliding_window_size": 5,
        "feature_step_size": 10,
        # Not measured here: if the model fails to load, raise it (the device log
        # shows the size needed)
        "tensor_arena_size": 30000,
        "minimum_esphome_version": "2024.7.0",
    },
}
with open(f"out/{name}.json", "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

size = os.path.getsize(f"out/{name}.tflite")
summary = (
    f"Model {name}.tflite: {size / 1024:.0f} KB, stride 3\n"
    f"Cutoff {cutoff}: false rejections {frr}, false accepts per hour {faph}\n"
)
print(summary)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write("```\n" + summary + "```\n")
