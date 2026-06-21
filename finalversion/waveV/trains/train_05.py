import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

WAVEV_DIR = Path(__file__).resolve().parents[1]
if str(WAVEV_DIR) not in sys.path:
    sys.path.insert(0, str(WAVEV_DIR))

from dataset import build_datasets
from device_utils import get_device_info, mps_status_message, select_device
from models import build_model


LATENCY_BINS = [
    ("no_v", None, None),
    ("lt6", 0.0, 6.0),
    ("6_7", 6.0, 7.0),
    ("7_8", 7.0, 8.0),
    ("8_9", 8.0, 9.0),
    ("9_10", 9.0, 10.0),
    ("ge10", 10.0, 999.0),
]

BIN_WEIGHTS = torch.tensor([1.6, 1.0, 1.1, 1.4, 2.0, 3.6], dtype=torch.float32)


def bin_key(exists, latency):
    if exists < 0.5:
        return "no_v"
    for name, lo, hi in LATENCY_BINS[1:]:
        if lo <= latency < hi:
            return name
    return "ge10"


def latency_to_bin_index(lat_true):
    bins = torch.zeros_like(lat_true, dtype=torch.long)
    bins = torch.where((lat_true >= 6.0) & (lat_true < 7.0), torch.ones_like(bins), bins)
    bins = torch.where((lat_true >= 7.0) & (lat_true < 8.0), torch.full_like(bins, 2), bins)
    bins = torch.where((lat_true >= 8.0) & (lat_true < 9.0), torch.full_like(bins, 3), bins)
    bins = torch.where((lat_true >= 9.0) & (lat_true < 10.0), torch.full_like(bins, 4), bins)
    bins = torch.where(lat_true >= 10.0, torch.full_like(bins, 5), bins)
    return bins


def make_weighted_sampler(dataset, tail_boost=1.0):
    exists = dataset.exists.numpy()
    latency = dataset.latency.numpy()
    keys = np.array([bin_key(float(e), float(lat)) for e, lat in zip(exists, latency)])
    unique, counts = np.unique(keys, return_counts=True)
    inv_freq = {k: 1.0 / c for k, c in zip(unique, counts)}
    tail_boost_map = {
        "lt6": 1.8,
        "8_9": 1.3,
        "9_10": 2.2,
        "ge10": 4.2,
    }
    weights = np.array(
        [inv_freq[k] * tail_boost_map.get(k, 1.0) * tail_boost for k in keys],
        dtype=np.float64,
    )
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(weights),
        replacement=True,
    )


def compute_r2(sum_sq_error, target_sum, target_sq_sum, count):
    if count <= 1:
        return 0.0
    total_sum_squares = target_sq_sum - (target_sum * target_sum) / count
    if total_sum_squares <= 1e-12:
        return 0.0
    return 1.0 - (sum_sq_error / total_sum_squares)


def focal_bce_with_logits(logits, targets, pos_weight, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight.to(logits.device),
        reduction="none",
    )
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal = alpha * torch.pow(1.0 - pt, gamma) * bce
    return focal.mean()


def compute_losses(outputs, batch, pos_weight, no_wave_pos_weight):
    exist_pred = outputs["exist"]
    exist_aux = outputs["exist_aux"]
    no_wave_guard = outputs["no_wave_guard"]
    exist_true = batch["exists"]
    lat_true = batch["latency"]
    mask = batch["mask"]

    loss_exist = focal_bce_with_logits(exist_pred, exist_true, pos_weight, alpha=0.35, gamma=2.0)
    loss_exist_aux = focal_bce_with_logits(exist_aux, exist_true, pos_weight, alpha=0.25, gamma=1.5)
    no_wave_target = 1.0 - exist_true
    loss_no_wave = focal_bce_with_logits(no_wave_guard, no_wave_target, no_wave_pos_weight, alpha=0.35, gamma=2.0)

    valid_idx = mask > 0.5
    if valid_idx.sum() > 0:
        true_valid = lat_true[valid_idx]
        bin_target = latency_to_bin_index(true_valid)

        loss_bin = F.cross_entropy(
            outputs["latency_bin_logits"][valid_idx],
            bin_target,
            weight=BIN_WEIGHTS.to(exist_pred.device),
        )

        row_idx = torch.arange(len(true_valid), device=exist_pred.device)
        chosen_latency = outputs["bin_latencies"][valid_idx][row_idx, bin_target]
        top2_latency = outputs["latency_top2"][valid_idx]

        point_weights = BIN_WEIGHTS.to(exist_pred.device)[bin_target]
        residual_huber = F.smooth_l1_loss(chosen_latency, true_valid, reduction="none")
        top2_huber = F.smooth_l1_loss(top2_latency, true_valid, reduction="none")
        top2_mse = F.mse_loss(top2_latency, true_valid, reduction="none")

        loss_residual = (
            0.35 * (residual_huber * point_weights).sum() / point_weights.sum()
            + 0.45 * (top2_huber * point_weights).sum() / point_weights.sum()
            + 0.20 * (top2_mse * point_weights).sum() / point_weights.sum()
        )
    else:
        loss_bin = torch.tensor(0.0, device=exist_pred.device)
        loss_residual = torch.tensor(0.0, device=exist_pred.device)

    total_loss = loss_exist + 0.20 * loss_exist_aux + 0.35 * loss_no_wave + 0.55 * loss_bin + 0.95 * loss_residual
    return total_loss, loss_exist, loss_exist_aux, loss_no_wave, loss_bin, loss_residual


def update_metrics(outputs, batch, totals):
    exist_pred = outputs["exist"]
    lat_pred = outputs["latency_raw"]
    exist_true = batch["exists"]
    lat_true = batch["latency"]
    mask = batch["mask"]

    preds = (torch.sigmoid(exist_pred) > 0.5).float()
    totals["correct"] += (preds == exist_true).float().sum().item()
    totals["samples"] += len(exist_true)

    valid_idx = mask > 0.5
    if valid_idx.sum() > 0:
        pred_valid = lat_pred[valid_idx]
        true_valid = lat_true[valid_idx]
        totals["abs_error"] += torch.abs(pred_valid - true_valid).sum().item()
        totals["sq_error"] += torch.square(pred_valid - true_valid).sum().item()
        totals["true_sum"] += true_valid.sum().item()
        totals["true_sq_sum"] += torch.square(true_valid).sum().item()
        totals["valid"] += valid_idx.sum().item()


def finalize_metrics(losses, totals, batches):
    mae = totals["abs_error"] / totals["valid"] if totals["valid"] > 0 else 0.0
    r2 = compute_r2(
        totals["sq_error"],
        totals["true_sum"],
        totals["true_sq_sum"],
        totals["valid"],
    )
    return {
        "total_loss": losses["total"] / batches,
        "exist_loss": losses["exist"] / batches,
        "exist_aux_loss": losses["exist_aux"] / batches,
        "no_wave_loss": losses["no_wave"] / batches,
        "bin_loss": losses["bin"] / batches,
        "residual_loss": losses["residual"] / batches,
        "accuracy": totals["correct"] / totals["samples"],
        "mae": mae,
        "latency_r2": r2,
    }


def run_epoch(model, loader, optimizer, device, pos_weight, no_wave_pos_weight, train=True):
    if train:
        model.train()
    else:
        model.eval()

    losses = {
        "total": 0.0,
        "exist": 0.0,
        "exist_aux": 0.0,
        "no_wave": 0.0,
        "bin": 0.0,
        "residual": 0.0,
    }
    totals = {
        "correct": 0.0,
        "samples": 0,
        "abs_error": 0.0,
        "sq_error": 0.0,
        "true_sum": 0.0,
        "true_sq_sum": 0.0,
        "valid": 0,
    }

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            outputs = model(batch["signal"], intensity=batch["intensity"])
            total_loss, loss_exist, loss_exist_aux, loss_no_wave, loss_bin, loss_residual = compute_losses(
                outputs,
                batch,
                pos_weight,
                no_wave_pos_weight,
            )
            if train:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        losses["total"] += total_loss.item()
        losses["exist"] += loss_exist.item()
        losses["exist_aux"] += loss_exist_aux.item()
        losses["no_wave"] += loss_no_wave.item()
        losses["bin"] += loss_bin.item()
        losses["residual"] += loss_residual.item()
        update_metrics(outputs, batch, totals)

    return finalize_metrics(losses, totals, len(loader))


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    exist_prob = []
    exist_aux_prob = []
    pred_latency = []
    true_exists = []
    true_latency = []
    mask = []
    pred_bin_idx = []
    bin_probs = []
    intensity = []

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(batch["signal"], intensity=batch["intensity"])
        exist_prob.append(torch.sigmoid(outputs["exist"]).cpu())
        exist_aux_prob.append(torch.sigmoid(outputs["exist_aux"]).cpu())
        pred_latency.append(outputs["latency_raw"].cpu())
        true_exists.append(batch["exists"].cpu())
        true_latency.append(batch["latency"].cpu())
        mask.append(batch["mask"].cpu())
        pred_bin_idx.append(outputs["pred_bin_idx"].cpu())
        bin_probs.append(outputs["latency_bin_probs"].cpu())
        intensity.append(batch["intensity"].cpu())

    return {
        "exist_prob": torch.cat(exist_prob).numpy(),
        "exist_aux_prob": torch.cat(exist_aux_prob).numpy(),
        "pred_latency": torch.cat(pred_latency).numpy(),
        "true_exists": torch.cat(true_exists).numpy().astype(np.int32),
        "true_latency": torch.cat(true_latency).numpy(),
        "mask": torch.cat(mask).numpy() > 0.5,
        "pred_bin_idx": torch.cat(pred_bin_idx).numpy(),
        "latency_bin_probs": torch.cat(bin_probs).numpy(),
        "intensity": torch.cat(intensity).numpy(),
    }


def pick_threshold_map(exist_prob, true_exists, pred_bin_idx):
    global_best = None
    thresholds = np.linspace(0.45, 0.90, 19)
    for thr in thresholds:
        preds = (exist_prob >= thr).astype(np.int32)
        tp = int(((preds == 1) & (true_exists == 1)).sum())
        tn = int(((preds == 0) & (true_exists == 0)).sum())
        fp = int(((preds == 1) & (true_exists == 0)).sum())
        fn = int(((preds == 0) & (true_exists == 1)).sum())
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        balanced_accuracy = 0.5 * (recall + specificity)
        score = (balanced_accuracy, specificity, recall)
        if global_best is None or score > global_best["score"]:
            global_best = {"threshold": float(thr), "score": score}

    threshold_map = {i: global_best["threshold"] for i in range(6)}
    for bin_idx in range(6):
        sel = pred_bin_idx == bin_idx
        if sel.sum() < 40:
            continue
        best = None
        for thr in thresholds:
            preds = (exist_prob[sel] >= thr).astype(np.int32)
            yt = true_exists[sel]
            tp = int(((preds == 1) & (yt == 1)).sum())
            tn = int(((preds == 0) & (yt == 0)).sum())
            fp = int(((preds == 1) & (yt == 0)).sum())
            fn = int(((preds == 0) & (yt == 1)).sum())
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            specificity = tn / (tn + fp) if (tn + fp) else 0.0
            balanced_accuracy = 0.5 * (recall + specificity)
            score = (balanced_accuracy, specificity, recall)
            if best is None or score > best["score"]:
                best = {"threshold": float(thr), "score": score}
        threshold_map[bin_idx] = best["threshold"]
    return threshold_map


def apply_threshold_map(exist_prob, pred_bin_idx, threshold_map):
    thresholds = np.array([threshold_map[int(idx)] for idx in pred_bin_idx], dtype=np.float32)
    return (exist_prob >= thresholds).astype(np.int32)


def evaluate_predictions(collected, threshold_map):
    exist_prob = collected["exist_prob"]
    pred_latency = collected["pred_latency"]
    true_exists = collected["true_exists"]
    true_latency = collected["true_latency"]
    mask = collected["mask"]
    pred_bin_idx = collected["pred_bin_idx"]

    preds = apply_threshold_map(exist_prob, pred_bin_idx, threshold_map)
    tp = int(((preds == 1) & (true_exists == 1)).sum())
    tn = int(((preds == 0) & (true_exists == 0)).sum())
    fp = int(((preds == 1) & (true_exists == 0)).sum())
    fn = int(((preds == 0) & (true_exists == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    if mask.sum():
        latency_mae = float(np.abs(pred_latency[mask] - true_latency[mask]).mean())
        latency_sq_error = float(np.square(pred_latency[mask] - true_latency[mask]).sum())
        target_sum = float(true_latency[mask].sum())
        target_sq_sum = float(np.square(true_latency[mask]).sum())
        latency_r2 = compute_r2(latency_sq_error, target_sum, target_sq_sum, int(mask.sum()))
    else:
        latency_mae = 0.0
        latency_r2 = 0.0

    per_bin_mae = {}
    for name, lo, hi in LATENCY_BINS[1:]:
        sel = mask & (true_latency >= lo) & (true_latency < hi)
        if sel.sum() > 0:
            per_bin_mae[name] = float(np.abs(pred_latency[sel] - true_latency[sel]).mean())

    return {
        "threshold_map": {str(k): float(v) for k, v in threshold_map.items()},
        "accuracy": float((preds == true_exists).mean()),
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "latency_mae": latency_mae,
        "latency_r2": latency_r2,
        "per_bin_mae": per_bin_mae,
    }


def main():
    wavev_root = Path(__file__).resolve().parents[1]
    data_dir = wavev_root.parent / "data"
    results_root = wavev_root / "results" / "05_model"
    run_dir = results_root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    use_reference_pair = True
    batch_size = 96
    epochs = 16
    lr = 6e-4
    weight_decay = 1e-4
    time_min = 0.0
    time_max = 10.0

    device_info = get_device_info()
    device = str(select_device(prefer_mps=True, prefer_cuda=True))

    if device == "cpu":
        torch.set_num_threads(4)

    print("Device:", device)
    print(mps_status_message(device_info))

    train_dataset, val_dataset, test_dataset = build_datasets(
        data_dir=data_dir,
        use_reference_pair=use_reference_pair,
        time_min=time_min,
        time_max=time_max,
    )

    pos = float((train_dataset.exists > 0.5).sum())
    neg = float((train_dataset.exists <= 0.5).sum())
    pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32)
    no_wave_pos_weight = torch.tensor([max(pos / max(neg, 1.0), 1.0)], dtype=torch.float32)

    sampler = make_weighted_sampler(train_dataset, tail_boost=1.0)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = build_model(
        5,
        in_channels=train_dataset.in_channels,
        latency_max=15.0,
        dropout=0.30,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = []
    best_score = None
    best_state = None
    best_threshold_map = {i: 0.5 for i in range(6)}

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device, pos_weight, no_wave_pos_weight, train=True)
        val_metrics = run_epoch(model, val_loader, optimizer, device, pos_weight, no_wave_pos_weight, train=False)

        val_collected = collect_predictions(model, val_loader, device)
        threshold_map = pick_threshold_map(
            val_collected["exist_prob"],
            val_collected["true_exists"],
            val_collected["pred_bin_idx"],
        )
        val_eval = evaluate_predictions(val_collected, threshold_map)

        row = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "val_threshold_eval": val_eval,
        }
        history.append(row)

        print(
            f"epoch={epoch:02d} "
            f"train_loss={train_metrics['total_loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"val_acc={val_eval['accuracy']:.4f} "
            f"val_bal_acc={val_eval['balanced_accuracy']:.4f} "
            f"val_spec={val_eval['specificity']:.4f} "
            f"val_mae={val_eval['latency_mae']:.4f}"
        )

        score = (val_eval["balanced_accuracy"], val_eval["specificity"], -val_eval["latency_mae"])
        if best_score is None or score > best_score:
            best_score = score
            best_threshold_map = threshold_map
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_collected = collect_predictions(model, test_loader, device)
    test_metrics = evaluate_predictions(test_collected, best_threshold_map)

    torch.save(model.state_dict(), run_dir / "best_model.pt")

    summary = {
        "model_name": "05_model",
        "use_reference_pair": use_reference_pair,
        "device": device,
        "device_info": device_info,
        "batch_size": batch_size,
        "epochs": epochs,
        "time_min": time_min,
        "time_max": time_max,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "best_threshold_map": {str(k): float(v) for k, v in best_threshold_map.items()},
        "test_metrics": test_metrics,
        "history": history,
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved:")
    print(run_dir / "best_model.pt")
    print(run_dir / "summary.json")
    print("\nTest metrics:")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
