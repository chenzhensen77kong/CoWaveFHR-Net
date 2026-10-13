import argparse
import os
import random
from glob import glob

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from WaveFHR_VNet import UNet
from utils import create_dir


SIGNAL_LENGTH = 4800
LABEL_DEC = 2


def set_seed(seed=500):
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class CTGDatasetTest(Dataset):
    def __init__(self, fhr_paths, label_dir):
        self.samples = []
        missing = []

        for fhr_path in fhr_paths:
            filename = os.path.basename(fhr_path)
            label_path = os.path.join(label_dir, filename)
            if not os.path.exists(label_path):
                missing.append(label_path)
            self.samples.append((fhr_path, label_path, filename))

        if missing:
            preview = "\n".join(missing[:6])
            raise FileNotFoundError(f"Missing label files:\n{preview}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        fhr_path, label_path, filename = self.samples[idx]
        fhr = np.load(fhr_path) / 255.0
        label = np.load(label_path)
        label = np.where(label == -1, LABEL_DEC, label)

        if len(fhr) != SIGNAL_LENGTH:
            raise ValueError(f"{filename} has {len(fhr)} points; expected {SIGNAL_LENGTH}.")

        return {
            "fhrs": torch.tensor(fhr, dtype=torch.float32).reshape(1, SIGNAL_LENGTH),
            "labels": torch.tensor(label, dtype=torch.int64),
            "file_name": filename,
        }


def dice_binary(preds, labels, class_idx, smooth=1e-6):
    pred_class = (preds == class_idx).float()
    label_class = (labels == class_idx).float()
    intersection = torch.sum(pred_class * label_class, dim=1)
    union = torch.sum(pred_class, dim=1) + torch.sum(label_class, dim=1)
    return (2.0 * intersection + smooth) / (union + smooth)


def iou_binary(preds, labels, class_idx, smooth=1e-6):
    pred_class = preds == class_idx
    label_class = labels == class_idx
    intersection = (pred_class & label_class).sum(dim=1).float()
    union = (pred_class | label_class).sum(dim=1).float()
    return (intersection + smooth) / (union + smooth)


def compute_metrics(preds, labels):
    dice_each_class = torch.stack(
        [dice_binary(preds, labels, class_idx) for class_idx in range(3)],
        dim=1,
    )
    iou_each_class = torch.stack(
        [iou_binary(preds, labels, class_idx) for class_idx in range(3)],
        dim=1,
    )

    correct = (preds == labels).sum(dim=1).float()
    accuracy = correct / labels.shape[1]

    return {
        "Dice": dice_each_class.mean(dim=1),
        "Dice_Normal": dice_each_class[:, 0],
        "Dice_Acc": dice_each_class[:, 1],
        "Dice_Dec": dice_each_class[:, 2],
        "IoU": iou_each_class.mean(dim=1),
        "IoU_Normal": iou_each_class[:, 0],
        "IoU_Acc": iou_each_class[:, 1],
        "IoU_Dec": iou_each_class[:, 2],
        "Accuracy": accuracy,
    }


def load_model(model_path, wavelet, device):
    model = UNet(1, 3, wavelet=wavelet).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def build_metrics_dataframe(model, dataloader, device, include_file_name=False, include_class_metrics=False):
    rows = []
    batch_counter = 0

    with torch.no_grad():
        for batch in dataloader:
            fhrs = batch["fhrs"].to(device)
            labels = batch["labels"].to(device)
            logits = model(fhrs)
            preds = torch.argmax(logits, dim=1)
            metrics = compute_metrics(preds.detach().cpu(), labels.detach().cpu())

            batch_size = preds.shape[0]
            for i in range(batch_size):
                row = {
                    "Batch": batch_counter,
                    "Dice": float(metrics["Dice"][i].item()),
                    "IoU": float(metrics["IoU"][i].item()),
                    "Accuracy": float(metrics["Accuracy"][i].item()),
                }
                if include_file_name:
                    row["FileName"] = batch["file_name"][i]
                if include_class_metrics:
                    for key in ["Dice_Normal", "Dice_Acc", "Dice_Dec", "IoU_Normal", "IoU_Acc", "IoU_Dec"]:
                        row[key] = float(metrics[key][i].item())
                rows.append(row)
                batch_counter += 1

            print(f"Finished batch {batch_counter}")

    return pd.DataFrame(rows)


def build_summary_dataframe(metrics_df):
    metric_columns = [
        column
        for column in metrics_df.columns
        if column not in {"Batch", "FileName"}
    ]

    rows = []
    for metric in metric_columns:
        rows.append({
            "Metric": metric,
            "Mean": metrics_df[metric].mean(),
            "Median": metrics_df[metric].median(),
            "Std": metrics_df[metric].std(ddof=0),
            "Min": metrics_df[metric].min(),
            "Max": metrics_df[metric].max(),
        })
    return pd.DataFrame(rows)


def save_xlsx(metrics_df, output_path):
    summary_df = build_summary_dataframe(metrics_df)
    create_dir([os.path.dirname(os.path.abspath(output_path))])

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Batch Metrics", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        workbook = writer.book
        for sheet_name in ["Batch Metrics", "Summary"]:
            worksheet = workbook[sheet_name]
            worksheet.freeze_panes = "A2"

            for cell in worksheet[1]:
                cell.style = "Headline 4"

            for column_cells in worksheet.columns:
                max_length = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
                column_letter = column_cells[0].column_letter
                worksheet.column_dimensions[column_letter].width = min(max(max_length + 2, 12), 28)

            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.000000"

    print(f"Saved Excel file: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate WaveFHR-VNet and save per-sample metrics to an xlsx file."
    )
    parser.add_argument(
        "--data-root",
        default=r"C:\Users\Administrator\Desktop\LCU_DB-66",
        help="Dataset root containing test_sigs and test_labels.",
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
        "--output-xlsx",
        default="batch_metrics_LCU_WaveFHR_VNet.xlsx",
        help="Output xlsx file path.",
    )
    parser.add_argument(
        "--include-file-name",
        action="store_true",
        help="Add a FileName column to the Batch Metrics sheet.",
    )
    parser.add_argument(
        "--include-class-metrics",
        action="store_true",
        help="Add Normal/Acc/Dec Dice and IoU columns.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=500)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    test_fhr_dir = os.path.join(args.data_root, "test_sigs")
    test_label_dir = os.path.join(args.data_root, "test_labels")
    test_fhr_paths = sorted(glob(os.path.join(test_fhr_dir, "*.npy")))

    if not test_fhr_paths:
        raise FileNotFoundError(f"No .npy files found in: {test_fhr_dir}")

    dataset = CTGDatasetTest(test_fhr_paths, label_dir=test_label_dir)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model_path, args.wavelet, device)

    print(f"Loaded {len(dataset)} test samples from {test_fhr_dir}")
    print(f"Using device: {device}")

    metrics_df = build_metrics_dataframe(
        model,
        dataloader,
        device,
        include_file_name=args.include_file_name,
        include_class_metrics=args.include_class_metrics,
    )
    save_xlsx(metrics_df, args.output_xlsx)

    print("......SUMMARY......")
    print(build_summary_dataframe(metrics_df))


if __name__ == "__main__":
    main()
