import argparse
import csv
import glob
import json
import os
import re
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

from preprocessing import TARGET_SR, augment_audio, clean_audio
from features import extract_mfcc
from conformer_model import build_conformer_model, sparse_focal_loss
from rubric import label_from_features

LABEL_MAP = {"poor": 0, "average": 1, "good": 2}
LABEL_NAMES = [name for name, _ in sorted(LABEL_MAP.items(), key=lambda kv: kv[1])]


MAX_FRAMES = 1200

WINDOW_SUFFIX = re.compile(r"_win\d+$")

LABEL_REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tedlium_label_report.csv")
METRICS = ["speech_rate_wpm", "filler_per_min", "pause_per_min", "pitch_std_hz"]
AUG_PART_SIZE = 250


def pad_or_truncate(mfcc: np.ndarray, max_frames: int = MAX_FRAMES) -> np.ndarray:
    t, f = mfcc.shape
    if t >= max_frames:
        return mfcc[:max_frames]
    pad = np.zeros((max_frames - t, f), dtype=mfcc.dtype)
    return np.vstack([mfcc, pad])


def load_labeled_dataset(data_dir: str, cache_path: str = None, force_refresh: bool = False,
                         return_files: bool = False):
    if cache_path and os.path.exists(cache_path) and not force_refresh:
        print(f"Loading cached features from {cache_path} ...")
        cached = np.load(cache_path)
        if not return_files:
            return cached["X"], cached["y"]
        if "files" in cached:
            return cached["X"], cached["y"], cached["files"]
        print("  (old cache without file names - re-extracting)")

    X, y, files = [], [], []
    for label_name, label_idx in LABEL_MAP.items():
        pattern = os.path.join(data_dir, label_name, "*.wav")
        paths = sorted(glob.glob(pattern))
        print(f"  {label_name}: {len(paths)} files")
        for n, path in enumerate(paths, 1):
            audio, sr = sf.read(path)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != TARGET_SR:

                import librosa
                audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
                sr = TARGET_SR
            mfcc = extract_mfcc(audio.astype(np.float32), sr)
            X.append(pad_or_truncate(mfcc).astype(np.float32))
            y.append(label_idx)
            files.append(os.path.splitext(os.path.basename(path))[0])
            if n % 1000 == 0:
                print(f"    {n}/{len(paths)}")

    if not X:
        raise ValueError(
            f"No .wav files found under {data_dir}/<good|average|poor>/. "
            "Populate this folder before training - see load_labeled_dataset() docstring."
        )

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    files = np.array(files)

    if cache_path:
        np.savez(cache_path, X=X, y=y, files=files)
        print(f"Cached extracted features to {cache_path}")

    if return_files:
        return X, y, files
    return X, y


def read_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import librosa
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=TARGET_SR)
    return audio.astype(np.float32)


def rubric_labels(files: np.ndarray, version: str) -> np.ndarray:
    """Labels from the measurements in tedlium_label_report.csv, using the chosen rubric
    version. The .wav files stay in their v1 folders; only the labels change."""
    with open(LABEL_REPORT, newline="", encoding="utf-8") as f:
        metrics = {r["clip_id"]: {k: float(r[k]) for k in METRICS} for r in csv.DictReader(f)}
    missing = [n for n in files if n not in metrics]
    if missing:
        raise SystemExit(f"{len(missing)} clips are missing from {LABEL_REPORT}, e.g. {missing[0]}")
    return np.array([LABEL_MAP[label_from_features(metrics[n], version)[0]] for n in files],
                    dtype=np.int32)


def _augment_one(task):
    """One augmented copy of a clip, cleaned exactly like a live recording, as MFCCs.
    The random generator is seeded by the clip name, so a stopped build gives the same
    result when it continues."""
    path, name, seed = task
    rng = np.random.RandomState((zlib.crc32(name.encode()) + seed) % (2 ** 32))
    audio = augment_audio(read_audio(path), TARGET_SR, rng)
    audio = clean_audio(audio, TARGET_SR)
    return pad_or_truncate(extract_mfcc(audio, TARGET_SR)).astype(np.float32)


def load_augmented(names: np.ndarray, paths: dict, cache_dir: str,
                   seed: int, workers: int) -> np.ndarray:
    """Augmented MFCCs for the given clips. Built in parts of AUG_PART_SIZE clips and saved
    to cache_dir, so Ctrl+C loses at most one part and the next run continues from there."""
    os.makedirs(cache_dir, exist_ok=True)
    parts = [names[i:i + AUG_PART_SIZE] for i in range(0, len(names), AUG_PART_SIZE)]
    out = []
    pool, started = None, False
    try:
        for p, part_names in enumerate(parts):
            part_path = os.path.join(cache_dir, f"part_{p:03d}.npz")
            if os.path.exists(part_path):
                cached = np.load(part_path)
                if list(cached["files"]) == list(part_names):
                    out.append(cached["X"])
                    continue
            if not started:
                started = True
                print(f"Building augmented features with {workers} worker(s) "
                      f"(safe to stop with Ctrl+C - it continues from the last saved part)...")
                if workers > 1:
                    pool = ProcessPoolExecutor(max_workers=workers)
            tasks = [(paths[n], n, seed) for n in part_names]
            X_part = list(pool.map(_augment_one, tasks, chunksize=4) if pool else map(_augment_one, tasks))
            X_part = np.array(X_part, dtype=np.float32)
            tmp = part_path[:-4] + ".tmp.npz"
            np.savez(tmp, X=X_part, files=part_names)
            os.replace(tmp, part_path)
            out.append(X_part)
            print(f"  augmented part {p + 1}/{len(parts)} saved")
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return np.concatenate(out) if out else np.zeros((0, MAX_FRAMES, 40), np.float32)


class TrainingBatches(tf.keras.utils.PyDataset):
    """Feeds training batches straight from the big feature arrays (no extra copy), with
    class weights as sample weights, and SpecAugment: random bands of MFCC coefficients and
    random stretches of time are hidden so the model can't rely on any single detail."""

    def __init__(self, sources, y, class_weight, batch_size, fill_value, spec_augment, seed):
        super().__init__()
        self.sources = sources  # list of (feature array, row indexes into that array)
        self.y = y
        self.sw = np.array([class_weight[int(c)] for c in y], dtype=np.float32)
        self.batch_size = batch_size
        self.fill = fill_value.astype(np.float32)
        self.spec_augment = spec_augment
        self.rng = np.random.RandomState(seed)
        self.order = self.rng.permutation(len(y))
        self.offsets = np.cumsum([0] + [len(idx) for _, idx in sources])

    def __len__(self):
        return int(np.ceil(len(self.y) / self.batch_size))

    def _row(self, k):
        s = np.searchsorted(self.offsets, k, side="right") - 1
        array, idx = self.sources[s]
        return array[idx[k - self.offsets[s]]]

    def __getitem__(self, b):
        ks = self.order[b * self.batch_size:(b + 1) * self.batch_size]
        x = np.stack([self._row(k) for k in ks]).astype(np.float32)
        if self.spec_augment:
            for i in range(len(x)):
                for _ in range(2):
                    w = self.rng.randint(0, 6)
                    f0 = self.rng.randint(0, x.shape[2] - w + 1)
                    x[i, :, f0:f0 + w] = self.fill[f0:f0 + w]
                for _ in range(2):
                    w = self.rng.randint(0, 51)
                    t0 = self.rng.randint(0, x.shape[1] - w + 1)
                    x[i, t0:t0 + w, :] = self.fill
        return x, self.y[ks], self.sw[ks]

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.y))


def split_by_talk(files: np.ndarray, val_split: float, test_split: float, seed: int):
    """Split so every window of a talk lands in the same set. A random per-clip split
    would put windows of the same speaker in both train and test, which inflates the scores."""
    talks = np.array([WINDOW_SUFFIX.sub("", f) for f in files])
    unique = np.unique(talks)
    rng = np.random.RandomState(seed)
    rng.shuffle(unique)
    n_test = int(len(unique) * test_split)
    n_val = int(len(unique) * val_split)
    test_talks = set(unique[:n_test])
    val_talks = set(unique[n_test:n_test + n_val])
    test_idx = np.where([t in test_talks for t in talks])[0]
    val_idx = np.where([t in val_talks for t in talks])[0]
    train_idx = np.where([t not in test_talks and t not in val_talks for t in talks])[0]
    return train_idx, val_idx, test_idx, len(unique)


class EpochMetrics(tf.keras.callbacks.Callback):
    """Scores the validation set after every epoch (loss, accuracy, per-class
    precision/recall/F1, macro F1) and appends a row to a CSV."""

    def __init__(self, X_val, y_val, csv_path, batch_size):
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.rows = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        probs = self.model.predict(self.X_val, batch_size=self.batch_size, verbose=0)
        pred = np.argmax(probs, axis=1)
        p_true = np.clip(probs[np.arange(len(self.y_val)), self.y_val], 1e-7, 1.0)
        p, r, f1, _ = precision_recall_fscore_support(
            self.y_val, pred, labels=list(range(len(LABEL_NAMES))), zero_division=0)

        row = {
            "epoch": epoch + 1,
            "train_loss": round(float(logs.get("loss", np.nan)), 4),
            "train_accuracy": round(float(logs.get("accuracy", np.nan)), 4),
            "val_loss": round(float(-np.mean(np.log(p_true))), 4),
            "val_accuracy": round(float(np.mean(pred == self.y_val)), 4),
            "val_macro_f1": round(float(np.mean(f1)), 4),
            "learning_rate": float(self.model.optimizer.learning_rate.numpy()),
        }
        for i, name in enumerate(LABEL_NAMES):
            row[f"{name}_precision"] = round(float(p[i]), 4)
            row[f"{name}_recall"] = round(float(r[i]), 4)
            row[f"{name}_f1"] = round(float(f1[i]), 4)
        self.rows.append(row)

        logs["val_loss"] = row["val_loss"]
        logs["val_accuracy"] = row["val_accuracy"]
        logs["val_macro_f1"] = row["val_macro_f1"]

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(self.rows)
        print(f"  val: loss {row['val_loss']:.4f} | acc {row['val_accuracy']:.4f} | "
              f"macro F1 {row['val_macro_f1']:.4f} | "
              + " | ".join(f"{n} F1 {row[f'{n}_f1']:.2f}" for n in LABEL_NAMES))


def plot_curves(rows: list, out_path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping the training curves image)")
        return

    epochs = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in rows], label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(epochs, [r["train_accuracy"] for r in rows], label="train")
    axes[1].plot(epochs, [r["val_accuracy"] for r in rows], label="validation")
    axes[1].set_title("Accuracy")
    axes[2].plot(epochs, [r["val_macro_f1"] for r in rows], label="macro F1", linewidth=2)
    for name in LABEL_NAMES:
        axes[2].plot(epochs, [r[f"{name}_f1"] for r in rows], label=f"{name} F1", alpha=0.7)
    axes[2].set_title("Validation F1")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Training curves saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Folder with good/average/poor subfolders of .wav clips")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--val_split", type=float, default=0.15)
    parser.add_argument("--test_split", type=float, default=0.15)
    parser.add_argument("--out", type=str, default="presentation_conformer.keras")
    parser.add_argument("--force_refresh", action="store_true",
                         help="Ignore any cached features and re-extract from the .wav files")
    parser.add_argument("--no_early_stop", action="store_true",
                         help="Epoch experiment: run every epoch instead of stopping when the "
                              "validation macro F1 stops improving")
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4,
                         help="Learning rate for the Adam optimizer (ignored with --resume, "
                              "which continues with the saved run's settings)")
    parser.add_argument("--resume", action="store_true",
                         help="Continue a stopped run from its last finished epoch "
                              "(use the same command as before, plus --resume)")
    parser.add_argument("--limit", type=int, default=None,
                         help="Train on a random subset of this many clips (quick test)")
    parser.add_argument("--rubric", choices=["v1", "v2"], default="v1",
                         help="v1 = labels from the dataset folders (original rubric). "
                              "v2 = labels recomputed with the TED-fitted rubric in rubric.py")
    parser.add_argument("--augment", action="store_true",
                         help="Add one noisy/echoey/laptop-mic copy of every training clip, "
                              "plus SpecAugment masking during training")
    parser.add_argument("--workers", type=int, default=4,
                         help="Processes used to build the augmented features (lower = "
                              "laptop stays more responsive)")
    parser.add_argument("--norm", choices=["batch", "layer"], default="batch",
                         help="Normalization inside the convolution module "
                              "(batch = original model, layer = more stable validation)")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--oversample_good", type=int, default=0,
                         help="Extra noisy copies of every 'good' training clip (needs --augment)")
    parser.add_argument("--focal_loss", action="store_true",
                         help="Focal loss instead of cross-entropy (focuses on hard clips)")
    parser.add_argument("--weight_decay", type=float, default=0.0,
                         help="Weight decay for AdamW (0 = plain Adam, as in the earlier runs)")
    parser.add_argument("--reduce_lr", action="store_true",
                         help="Halve the learning rate when validation macro F1 stops "
                              "improving for 2 epochs")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed for the train/val/test split, so it's reproducible - "
                              "evaluate.py needs the EXACT same split to report honest metrics "
                              "on truly held-out data, not clips the model already trained on.")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)

    # Never overwrite a finished model (e.g. the deployed presentation_conformer.keras).
    base = os.path.splitext(args.out)[0]
    if not args.resume and (os.path.exists(args.out) or os.path.exists(base + "_epochs.csv")):
        raise SystemExit(f"{args.out} already exists - refusing to overwrite it. "
                         "Use a different --out, or add --resume to continue that run.")
    settings_path = base + "_settings.json"
    if args.resume and os.path.exists(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            saved = json.load(f)
        for key in ("rubric", "augment", "norm", "dropout", "seed", "limit",
                    "oversample_good", "focal_loss", "weight_decay", "reduce_lr"):
            if key in saved and saved[key] != getattr(args, key):
                raise SystemExit(f"--resume must use the same settings as the first run: "
                                 f"--{key} was {saved[key]}, now {getattr(args, key)}")

    cache_path = os.path.join(args.data_dir, "_features_cache.npz")
    print("Loading and featurizing dataset...")
    X, y, files = load_labeled_dataset(args.data_dir, cache_path=cache_path,
                                       force_refresh=args.force_refresh, return_files=True)
    print(f"Total samples: {len(X)}  |  feature shape: {X.shape[1:]}")
    if args.rubric != "v1":
        y = rubric_labels(files, args.rubric)
    print(f"Rubric {args.rubric} labels: " + ", ".join(
        f"{n} {int(np.sum(y == i))}" for i, n in enumerate(LABEL_NAMES)))

    train_idx, val_idx, test_idx, n_talks = split_by_talk(files, args.val_split, args.test_split, args.seed)
    if args.limit:
        rng = np.random.RandomState(args.seed)
        scale = args.limit / len(X)
        train_idx, val_idx, test_idx = (
            np.sort(rng.choice(i, max(1, int(len(i) * scale)), replace=False))
            for i in (train_idx, val_idx, test_idx))
        print(f"  --limit: using {len(train_idx) + len(val_idx) + len(test_idx)} clips")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    split_path = args.out + ".split.npz"
    np.savez(split_path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, seed=args.seed)
    print(f"Split by talk ({n_talks} talks): train {len(train_idx)} | val {len(val_idx)} | "
          f"test {len(test_idx)} clips. Saved to {split_path} (for evaluate.py)")
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump({k: getattr(args, k) for k in ("rubric", "augment", "norm", "dropout", "lr",
                                                 "batch_size", "epochs", "patience", "seed",
                                                 "limit", "no_early_stop", "oversample_good",
                                                 "focal_loss", "weight_decay", "reduce_lr")},
                  f, indent=2)

    y_train = y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    sources = [(X, train_idx)]
    if args.augment:
        names = files[train_idx]
        paths = {os.path.splitext(os.path.basename(pth))[0]: pth
                 for label_name in LABEL_MAP
                 for pth in glob.glob(os.path.join(args.data_dir, label_name, "*.wav"))}
        cache_dir = os.path.join(args.data_dir, "_augmented_cache"
                                 + (f"_limit{args.limit}" if args.limit else ""))
        X_aug = load_augmented(names, paths, cache_dir, args.seed, args.workers)
        sources.append((X_aug, np.arange(len(X_aug))))
        y_orig = y_train
        y_train = np.concatenate([y_train, y_train])
        print(f"Training on {len(y_train)} clips ({len(train_idx)} original + "
              f"{len(X_aug)} augmented copies)")

        # Extra noisy copies of the 'good' clips, each with different random noise/echo,
        # kept in their own folders so the cache above (used by Experiments A/B) is untouched.
        good_names = names[y_orig == LABEL_MAP["good"]]
        for k in range(1, args.oversample_good + 1):
            extra_dir = os.path.join(args.data_dir, f"_augmented_cache_{args.rubric}_good_copy{k}"
                                     + (f"_limit{args.limit}" if args.limit else ""))
            X_good = load_augmented(good_names, paths, extra_dir, args.seed + 1000 * k, args.workers)
            sources.append((X_good, np.arange(len(X_good))))
            y_train = np.concatenate([y_train, np.full(len(X_good), LABEL_MAP["good"], np.int32)])
            print(f"  + {len(X_good)} extra 'good' copies (copy {k}) -> {len(y_train)} clips")
    elif args.oversample_good:
        raise SystemExit("--oversample_good needs --augment")

    weights = compute_class_weight("balanced", classes=np.arange(len(LABEL_NAMES)), y=y_train)
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    print("Class weights: " + ", ".join(f"{LABEL_NAMES[i]} {w:.2f}" for i, w in class_weight.items()))

    # SpecAugment hides parts of the MFCCs by filling them with the average value, which
    # becomes 0 after the model's own normalization layer.
    fill_value = X[train_idx[::10]].reshape(-1, X.shape[-1]).mean(axis=0)
    train_batches = TrainingBatches(sources, y_train, class_weight, args.batch_size,
                                    fill_value, spec_augment=args.augment, seed=args.seed)

    epochs_csv = base + "_epochs.csv"
    last_path = base + "_last.keras"

    done_rows = []
    if args.resume:
        if not (os.path.exists(last_path) and os.path.exists(epochs_csv)):
            raise SystemExit(f"Nothing to resume: {last_path} or {epochs_csv} not found. "
                             "Run without --resume to start training.")
        with open(epochs_csv, newline="", encoding="utf-8") as f:
            done_rows = [{k: (int(v) if k == "epoch" else float(v) if v not in ("", None) else np.nan)
                          for k, v in r.items()} for r in csv.DictReader(f)]
        print(f"Resuming from {last_path}: {len(done_rows)} epochs already done")
        model = tf.keras.models.load_model(last_path)
    else:
        # MFCC values range from about -600 to +200; the model learns far better on
        # standardised input. The layer is saved inside the model, so main.py needs no change.
        normalizer = tf.keras.layers.Normalization(axis=-1, name="mfcc_norm")
        normalizer.adapt(X[train_idx].reshape(-1, X.shape[-1])[::50])

        model = build_conformer_model(
            input_shape=X.shape[1:], num_classes=len(LABEL_MAP), normalizer=normalizer,
            dropout=args.dropout, norm=args.norm,
        )
        optimizer = (tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
                     if args.weight_decay > 0 else tf.keras.optimizers.Adam(learning_rate=args.lr))
        model.compile(
            optimizer=optimizer,
            loss=sparse_focal_loss if args.focal_loss else "sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
    model.summary()
    print(f"Learning rate: {float(model.optimizer.learning_rate.numpy()):g}")

    initial_epoch = len(done_rows)
    if initial_epoch >= args.epochs:
        raise SystemExit(f"All {args.epochs} epochs are already done - nothing to resume.")
    best_so_far = max((r["val_macro_f1"] for r in done_rows), default=None)

    metrics_cb = EpochMetrics(X_val, y_val, epochs_csv, args.batch_size)
    metrics_cb.rows = done_rows
    callbacks = [
        metrics_cb,
        tf.keras.callbacks.ModelCheckpoint(args.out, monitor="val_macro_f1", mode="max",
                                           save_best_only=True,
                                           initial_value_threshold=best_so_far),
        # Saved after every epoch so a stopped run can continue with --resume.
        tf.keras.callbacks.ModelCheckpoint(last_path),
    ]
    if args.reduce_lr:
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1", mode="max", factor=0.5, patience=2, min_lr=1e-6, verbose=1))
    if not args.no_early_stop:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=args.patience))

    model.fit(
        train_batches,
        epochs=args.epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
    )

    rows = metrics_cb.rows
    best = max(rows, key=lambda r: r["val_macro_f1"])
    print(f"\nPer-epoch results saved to {base}_epochs.csv")
    print("\nEpoch  val_acc  macro_F1  " + "  ".join(f"{n}_F1" for n in LABEL_NAMES))
    for r in rows:
        if r["epoch"] % 10 == 0 or r is best:
            print(f"{r['epoch']:>5}  {r['val_accuracy']:.4f}   {r['val_macro_f1']:.4f}  "
                  + "  ".join(f"{r[f'{n}_f1']:>{len(n) + 3}.4f}" for n in LABEL_NAMES)
                  + ("   <- best" if r is best else ""))
    plot_curves(rows, base + "_curves.png")
    print(f"Best epoch: {best['epoch']} (val macro F1 {best['val_macro_f1']:.4f}, "
          f"val accuracy {best['val_accuracy']:.4f}). That model is saved to {args.out}")
    print("Next: run evaluate.py to score it on the unseen test talks.")


if __name__ == "__main__":
    main()
