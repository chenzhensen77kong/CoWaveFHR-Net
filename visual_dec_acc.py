import argparse
import os
import random
from glob import glob

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils import create_dir
from WaveFHR_VNet import UNet

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABEL_ACC = 1
LABEL_DEC = 2
SIGNAL_LENGTH = 4800


def set_seed(seed=200):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def to_1d_numpy_signal(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().squeeze().numpy().copy()
    else:
        x = np.asarray(x).squeeze().copy()
    return x


def to_1d_numpy_label(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.ndim == 3:
            x = torch.argmax(x, dim=1)
        x = x.squeeze().numpy().copy()
    else:
        x = np.asarray(x).squeeze().copy()
        if x.ndim == 2 and x.shape[0] == 3:
            x = np.argmax(x, axis=0)
    return x.astype(np.int64)


def filter_fhr(fhr, sampling_rate=4, cutoff_frequency=0.3, filter_order=6):
    fhr = np.asarray(fhr, dtype=np.float32).reshape(-1)
    try:
        from scipy.signal import butter, filtfilt

        nyquist = sampling_rate * 0.5
        b, a = butter(
            filter_order,
            cutoff_frequency / nyquist,
            btype="low",
            analog=False,
        )
        return filtfilt(b, a, fhr)
    except (ImportError, ValueError):
        return fhr


def find_regions(label, cls):
    label = np.asarray(label, dtype=np.int64).reshape(-1)
    padded = np.zeros(len(label) + 2, dtype=np.int64)
    padded[1:-1] = label
    starts = np.where((padded[:-1] != cls) & (padded[1:] == cls))[0]
    ends = np.where((padded[:-1] == cls) & (padded[1:] != cls))[0] - 1
    if len(starts) == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((starts, ends))


def region(label):
    return find_regions(label, LABEL_ACC), find_regions(label, LABEL_DEC)


def estimate_predicted_baseline(fhr, pred_label, sampling_rate=4):
    """
    Estimate a baseline because WaveFHR-VNet predicts classes only.

    Predicted acceleration/deceleration points are removed, the remaining
    normal points are interpolated, and a one-minute moving average is used.
    """
    fhr = np.asarray(fhr, dtype=np.float64).reshape(-1)
    pred_label = np.asarray(pred_label, dtype=np.int64).reshape(-1)
    x = np.arange(len(fhr))
    normal_mask = pred_label == 0

    if normal_mask.sum() < 2:
        normal_signal = fhr.copy()
    else:
        normal_signal = np.interp(x, x[normal_mask], fhr[normal_mask])

    window = max(3, int(60 * sampling_rate))
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(normal_signal, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def visual_acc_dec(
    fhr,
    ground_labels,
    pred_labels,
    ground_baseline,
    filename,
    save_dir,
    mode="pred",
):
    create_dir([save_dir])

    fhr = to_1d_numpy_signal(fhr) * 255.0
    fhr = filter_fhr(
        fhr,
        sampling_rate=4,
        cutoff_frequency=0.3,
        filter_order=6,
    )
    ground_cls = to_1d_numpy_label(ground_labels)
    pred_cls = to_1d_numpy_label(pred_labels)
    ground_baseline = to_1d_numpy_signal(ground_baseline)

    if mode == "real":
        show_cls = ground_cls
        baseline = ground_baseline
        suffix = "real"
    elif mode == "pred":
        show_cls = pred_cls
        baseline = estimate_predicted_baseline(fhr, pred_cls)
        suffix = "pred"
    else:
        raise ValueError("mode must be 'real' or 'pred'")

    if not (len(fhr) == len(show_cls) == len(baseline)):
        raise ValueError(
            f"Length mismatch for {filename}: "
            f"FHR={len(fhr)}, label={len(show_cls)}, baseline={len(baseline)}"
        )

    acc_regions, dec_regions = region(show_cls)
    x = np.arange(len(fhr))

    fig, ax = plt.subplots(figsize=(20, 5))
    ax.set_facecolor("#f7f7f7")
    ax.fill_between(
        x,
        baseline - 15,
        baseline + 15,
        color="lightgreen",
        alpha=0.20,
        label="Baseline +/-15",
    )
    ax.plot(x, fhr, color="black", linewidth=1.5, label="FHR")
    ax.plot(
        x,
        baseline,
        color="mediumseagreen",
        linestyle="--",
        linewidth=2.0,
        label="Baseline",
    )

    first_acc = True
    for start, end in acc_regions:
        ax.axvspan(
            int(start),
            int(end) + 1,
            color="gold",
            alpha=0.35,
            label="Acceleration" if first_acc else None,
        )
        first_acc = False

    first_dec = True
    for start, end in dec_regions:
        ax.axvspan(
            int(start),
            int(end) + 1,
            color="cornflowerblue",
            alpha=0.35,
            label="Deceleration" if first_dec else None,
        )
        first_dec = False

    file_base = os.path.splitext(filename)[0]
    ax.set_title(f"File: {file_base} ({suffix})", fontsize=14)
    ax.set_xlabel("Time")
    ax.set_ylabel("FHR")
    ax.grid(True, linestyle="--", alpha=0.6)

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper right")

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"{file_base}_{suffix}_single.png")
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")


class CTGDatasetTest(Dataset):
    def __init__(self, fhr_paths, label_dir, baseline_dir):
        self.samples = []
        missing = []

        for fhr_path in fhr_paths:
            filename = os.path.basename(fhr_path)
            label_path = os.path.join(label_dir, filename)
            baseline_path = os.path.join(baseline_dir, filename)
            if not os.path.exists(label_path):
                missing.append(label_path)
            if not os.path.exists(baseline_path):
                missing.append(baseline_path)
            self.samples.append((fhr_path, label_path, baseline_path, filename))

        if missing:
            preview = "\n".join(missing[:6])
            raise FileNotFoundError(f"Missing label or baseline files:\n{preview}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fhr_path, label_path, baseline_path, filename = self.samples[idx]
        fhr = np.load(fhr_path) / 255.0
        label = np.load(label_path)
        label = np.where(label == -1, LABEL_DEC, label)
        baseline = np.load(baseline_path)

        if len(fhr) != SIGNAL_LENGTH:
            raise ValueError(
                f"{filename} has {len(fhr)} points; expected {SIGNAL_LENGTH}."
            )

        return {
            "fhrs": torch.tensor(fhr, dtype=torch.float32).reshape(1, SIGNAL_LENGTH),
            "labels": torch.tensor(label, dtype=torch.int64),
            "baselines": torch.tensor(baseline, dtype=torch.float32),
            "file_name": filename,
        }


def load_model(model_path, wavelet, device):
    model = UNet(1, 3, wavelet=wavelet).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate real and predicted plots for every WaveFHR-VNet test sample."
    )
    parser.add_argument(
        "--data-root",
        default=r"C:\Users\Administrator\Desktop\LCU_DB-66",
        help="Dataset root containing test_sigs, test_labels and test_regression.",
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join("trained_model", "model_SMU.pt"),
        help="Path to the WaveFHR-VNet state_dict.",
    )
    parser.add_argument(
        "--wavelet",
        default="db4",
        help="Wavelet used during training. Default matches train.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="acc_dec_results",
        help="Directory where all real/pred PNG files are saved.",
    )
    parser.add_argument("--seed", type=int, default=500)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    test_fhr_dir = os.path.join(args.data_root, "test_sigs")
    test_label_dir = os.path.join(args.data_root, "test_labels")
    test_baseline_dir = os.path.join(args.data_root, "test_regression")
    test_fhr_paths = sorted(glob(os.path.join(test_fhr_dir, "*.npy")))

    if not test_fhr_paths:
        raise FileNotFoundError(f"No .npy files found in: {test_fhr_dir}")

    dataset = CTGDatasetTest(
        test_fhr_paths,
        label_dir=test_label_dir,
        baseline_dir=test_baseline_dir,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model_path, args.wavelet, device)
    create_dir([args.output_dir])

    print(f"Loaded {len(dataset)} test samples from {test_fhr_dir}")
    print(f"Using device: {device}")

    for index, batch in enumerate(dataloader, start=1):
        fhrs = batch["fhrs"].to(device)
        labels = batch["labels"].to(device)
        baselines = batch["baselines"].to(device)
        filename = batch["file_name"][0]

        with torch.no_grad():
            preds = model(fhrs)

        visual_acc_dec(
            fhr=fhrs,
            ground_labels=labels,
            pred_labels=preds,
            ground_baseline=baselines,
            filename=filename,
            save_dir=args.output_dir,
            mode="real",
        )
        visual_acc_dec(
            fhr=fhrs,
            ground_labels=labels,
            pred_labels=preds,
            ground_baseline=baselines,
            filename=filename,
            save_dir=args.output_dir,
            mode="pred",
        )
        print(f"[{index}/{len(dataset)}] Finished {filename}")

    print(f"All {len(dataset) * 2} images saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
