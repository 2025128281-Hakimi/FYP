"""Picks presentation samples for Accuracy Testing (Chapter 3, 3.5.2 / Chapter 4, 4.3.2).

The samples come from the held-out TEST set only, so the Conformer model has never
heard these speakers. Each sample already has a quality label from the rubric.

The files are renamed S01.wav, S02.wav, ... in random order, so you can't tell the
label from the name while testing. The real labels are in answer_key.csv - open it
only after you have written down all the system's predictions.

Usage (from the source folder):
    ..\\venv\\Scripts\\python.exe pick_accuracy_clips.py
    ..\\venv\\Scripts\\python.exe pick_accuracy_clips.py --per_class 10
"""
import argparse
import csv
import os
import shutil

import numpy as np
import soundfile as sf

# Same order as train.py (importing train.py would load TensorFlow for nothing).
LABEL_MAP = {"poor": 0, "average": 1, "good": 2}
LABEL_NAMES = list(LABEL_MAP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=os.path.join("..", "data", "tedlium_clips"))
    parser.add_argument("--split", default="presentation_conformer.keras.split.npz",
                        help="Split file saved by train.py for the deployed model")
    parser.add_argument("--per_class", type=int, default=5)
    parser.add_argument("--out", default=os.path.join("..", "accuracy_test"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    # Same file order train.py used, so the split indexes point at the right clips.
    files, labels = [], []
    for label_name in LABEL_MAP:
        folder = os.path.join(args.data_dir, label_name)
        for name in sorted(f for f in os.listdir(folder) if f.endswith(".wav")):
            files.append(os.path.join(folder, name))
            labels.append(label_name)
    files, labels = np.array(files), np.array(labels)

    test_idx = np.load(args.split)["test_idx"]
    print(f"Test set: {len(test_idx)} clips")

    rng = np.random.RandomState(args.seed)
    chosen = []
    for label_name in LABEL_NAMES:
        candidates = [i for i in test_idx if labels[i] == label_name]
        # One clip per talk, so the samples come from different speakers.
        rng.shuffle(candidates)
        seen_talks, picked = set(), []
        for i in candidates:
            talk = os.path.basename(files[i]).rsplit("_win", 1)[0]
            if talk not in seen_talks:
                seen_talks.add(talk)
                picked.append(i)
            if len(picked) == args.per_class:
                break
        print(f"  {label_name}: picked {len(picked)} of {len(candidates)}")
        chosen.extend(picked)

    rng.shuffle(chosen)
    os.makedirs(args.out, exist_ok=True)
    key_path = os.path.join(args.out, "answer_key.csv")
    with open(key_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample", "actual_label", "duration_sec", "original_clip"])
        for n, i in enumerate(chosen, 1):
            sample = f"S{n:02d}"
            shutil.copy(files[i], os.path.join(args.out, sample + ".wav"))
            duration = round(sf.info(files[i]).duration, 1)
            writer.writerow([sample, labels[i], duration, os.path.basename(files[i])])

    print(f"\nCopied {len(chosen)} samples to {os.path.abspath(args.out)}")
    print(f"Answer key: {os.path.abspath(key_path)} (open it only after testing)")


if __name__ == "__main__":
    main()
