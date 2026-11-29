"""Downloads room impulse responses and background audio for augmentation.

From microWakeWord's training notebook (itself from openWakeWord). The data has mixed
licences and usage restrictions: models trained with it are for non-commercial,
personal use.
"""

import os
import subprocess
from pathlib import Path

import datasets
import numpy as np
import scipy.io.wavfile
from tqdm import tqdm


def save(path, array):
    scipy.io.wavfile.write(path, 16000, (np.clip(array, -1, 1) * 32767).astype(np.int16))


def convert_dir(pattern_root, pattern, out_dir, ext):
    os.makedirs(out_dir, exist_ok=True)
    files = [str(p) for p in Path(pattern_root).glob(pattern)]
    ds = datasets.Dataset.from_dict({"audio": files}).cast_column(
        "audio", datasets.Audio(sampling_rate=16000)
    )
    for row in tqdm(ds, desc=out_dir, mininterval=30):
        name = Path(row["audio"]["path"]).name.replace(ext, ".wav")
        save(os.path.join(out_dir, name), row["audio"]["array"])


def wget(url, path):
    subprocess.run(["wget", "-q", "-O", path, url], check=True)


# MIT room impulse responses
os.makedirs("mit_rirs", exist_ok=True)
rirs = datasets.load_dataset(
    "davidscripka/MIT_environmental_impulse_responses", split="train", streaming=True
)
for row in tqdm(rirs, desc="mit_rirs", mininterval=30):
    save(os.path.join("mit_rirs", row["audio"]["path"].split("/")[-1]), row["audio"]["array"])

# One part of AudioSet's balanced set (one of 38 Parquet shards, about 700 MB of FLAC)
os.makedirs("audioset", exist_ok=True)
wget(
    "https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train/09.parquet",
    "audioset/09.parquet",
)
os.makedirs("audioset_16k", exist_ok=True)
audioset = datasets.load_dataset(
    "parquet", data_files={"train": "audioset/09.parquet"}, split="train"
).cast_column("audio", datasets.Audio(sampling_rate=16000))
for row in tqdm(audioset, desc="audioset_16k", mininterval=30):
    save(os.path.join("audioset_16k", row["video_id"] + ".wav"), row["audio"]["array"])
subprocess.run(["rm", "-rf", "audioset"], check=True)

# Free Music Archive, extra small set
os.makedirs("fma", exist_ok=True)
wget("https://huggingface.co/datasets/mchl914/fma_xsmall/resolve/main/fma_xs.zip", "fma/fma_xs.zip")
subprocess.run(["unzip", "-q", "fma_xs.zip"], cwd="fma", check=True)
os.remove("fma/fma_xs.zip")
convert_dir("fma", "**/*.mp3", "fma_16k", ".mp3")
subprocess.run(["rm", "-rf", "fma"], check=True)

for d in ("mit_rirs", "audioset_16k", "fma_16k"):
    print(d, len(os.listdir(d)), "files")
