"""Phase 7 training/validation loops, orchestration, and seeding."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from ..eval.metrics import binary_metrics, pr_auc, roc_auc, select_threshold
from ..models.aviscan_model import AviScanReferralModel
from .checkpoint import _default_json, load_checkpoint, save_checkpoint
from .dataset import make_train_val_loaders
from .losses import combined_referral_lesion_loss


def seed_everything(seed: int) -> None:
    """Seed python, numpy, and torch (plus CUDA when available)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_epoch(
    model,
    loader,
    optimizer,
    cfg,
    *,
    pos_weight: Optional[float] = None,
    lambda_aux: float = 1.0,
) -> Dict[str, Any]:
    """Run one training epoch over ``loader``. Returns mean loss stats."""
    model.train()
    device = next(model.parameters()).device
    total = main = aux = 0.0
    grad_norm_sum = 0.0
    steps = 0
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["referral"].to(device)
        masks = batch["masks"].to(device)
        available = batch["available"].to(device)
        logits, local_logits, _ = model.forward_with_attention(images)
        loss, m, a = combined_referral_lesion_loss(
            logits,
            targets,
            local_logits,
            masks,
            available,
            pos_weight=pos_weight,
            lambda_aux=lambda_aux,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = None
        if cfg.grad_clip_norm and cfg.grad_clip_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip_norm
            ).item()
        optimizer.step()
        total += float(loss.item())
        main += float(m.item())
        aux += float(a.item())
        if grad_norm is not None:
            grad_norm_sum += grad_norm
        steps += 1
    denom = max(steps, 1)
    return {
        "loss": total / denom,
        "main_loss": main / denom,
        "aux_loss": aux / denom,
        "grad_norm": (grad_norm_sum / denom) if steps else 0.0,
        "steps": steps,
    }


def validate_epoch(
    model,
    loader,
    cfg,
    *,
    pos_weight: Optional[float] = None,
    lambda_aux: float = 1.0,
) -> Dict[str, Any]:
    """Run one validation pass. Returns loss stats plus probabilities/targets.

    The probabilities are ``sigmoid(logit)`` of the raw referral logits; no
    threshold is applied here — thresholding happens in metric evaluation.
    """
    model.eval()
    device = next(model.parameters()).device
    total = main = aux = 0.0
    steps = 0
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["referral"].to(device)
            masks = batch["masks"].to(device)
            available = batch["available"].to(device)
            logits, local_logits, _ = model.forward_with_attention(images)
            loss, m, a = combined_referral_lesion_loss(
                logits,
                targets,
                local_logits,
                masks,
                available,
                pos_weight=pos_weight,
                lambda_aux=lambda_aux,
            )
            total += float(loss.item())
            main += float(m.item())
            aux += float(a.item())
            steps += 1
            all_logits.append(logits.detach().cpu())
            all_targets.append(targets.detach().cpu())
    denom = max(steps, 1)
    logits_cat = torch.cat(all_logits) if all_logits else torch.zeros(0)
    targets_cat = torch.cat(all_targets) if all_targets else torch.zeros(0)
    probabilities = (
        logits_cat.sigmoid().reshape(-1).numpy() if logits_cat.numel() else np.zeros(0)
    )
    targets_np = targets_cat.reshape(-1).numpy() if targets_cat.numel() else np.zeros(0)
    return {
        "loss": total / denom,
        "main_loss": main / denom,
        "aux_loss": aux / denom,
        "steps": steps,
        "logits": logits_cat,
        "targets": targets_cat,
        "probabilities": probabilities,
        "targets_np": targets_np,
    }


def _epoch_metrics(targets_np, probabilities):
    metrics = binary_metrics(targets_np, probabilities)
    metrics["roc_auc"] = roc_auc(targets_np, probabilities)
    metrics["pr_auc"] = pr_auc(targets_np, probabilities)
    return metrics


def run_training(
    cfg,
    *,
    train_manifest,
    val_manifest,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the full training loop and return a report dict.

    Saves ``best.pt`` (highest val ROC-AUC, val-loss tie-break) and
    ``last.pt`` into ``cfg.run_dir`` when set, plus a sidecar JSON per
    checkpoint and a final ``report.json``.
    """
    seed_everything(cfg.seed)
    device = cfg.device
    if device != "cpu":
        raise ValueError(f"unsupported device {device!r}: Phase 7 runs on CPU")

    pos_weight = cfg.pos_weight if cfg.pos_weight is not None else 1.0
    model = AviScanReferralModel(**cfg.model_kwargs())
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience,
    )

    train_loader, val_loader = make_train_val_loaders(
        train_manifest,
        val_manifest,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        augment_config=cfg.aug_config,
        size=cfg.img_size,
        lesion_mask_size=cfg.lesion_mask_size,
    )

    # -- resume --------------------------------------------------------------
    start_epoch = 0
    global_step = 0
    best_auc = -1.0
    best_val_metrics: Optional[Dict[str, Any]] = None
    if cfg.resume_from:
        ck = load_checkpoint(cfg.resume_from)
        model.load_state_dict(ck["model_state_dict"])
        if ck.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        if ck.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        global_step = int(ck.get("global_step", 0))
        best_auc = float((ck.get("best_val_metrics") or {}).get("roc_auc", -1.0))

    run_dir = Path(cfg.run_dir) if cfg.run_dir else None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)

    history: list = []
    stalled = 0
    best_epoch: Optional[int] = None

    for epoch in range(start_epoch, cfg.epochs):
        t = train_epoch(
            model,
            train_loader,
            optimizer,
            cfg,
            pos_weight=pos_weight,
            lambda_aux=cfg.lambda_aux,
        )
        v = validate_epoch(
            model,
            val_loader,
            cfg,
            pos_weight=pos_weight,
            lambda_aux=cfg.lambda_aux,
        )
        metrics = _epoch_metrics(v["targets_np"], v["probabilities"])
        auc = metrics["roc_auc"]
        scheduler.step(v["loss"])
        global_step += t["steps"]

        rec = {
            "epoch": epoch,
            "train_loss": t["loss"],
            "train_main_loss": t["main_loss"],
            "train_aux_loss": t["aux_loss"],
            "val_loss": v["loss"],
            "val_main_loss": v["main_loss"],
            "val_aux_loss": v["aux_loss"],
            "val_roc_auc": auc,
            "val_pr_auc": metrics["pr_auc"],
            "val_sensitivity": metrics["sensitivity"],
            "val_specificity": metrics["specificity"],
            "val_f1": metrics["f1"],
            "val_threshold": metrics["threshold"],
            "grad_norm": t["grad_norm"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(rec)

        # Bootstrap: the first epoch always establishes the best checkpoint.
        # A NaN AUC (single-class validation split) never counts as improvement.
        if best_epoch is None:
            improved = True
        elif np.isnan(auc):
            improved = False
        else:
            improved = auc > best_auc + cfg.min_delta
        if improved:
            best_auc = auc
            best_epoch = epoch
            best_val_metrics = dict(metrics)
            best_val_metrics["val_loss"] = v["loss"]
            if run_dir is not None:
                save_checkpoint(
                    run_dir / "best.pt",
                    epoch=epoch,
                    global_step=global_step,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=cfg,
                    best_val_metrics=best_val_metrics,
                    metrics_history=history,
                    threshold=metrics["threshold"],
                    data_provenance=provenance,
                    rng_state={"torch": torch.get_rng_state().tolist()},
                )
            stalled = 0
        else:
            stalled += 1

        if run_dir is not None and (
            epoch == cfg.epochs - 1
            or (cfg.checkpoint_every and (epoch - start_epoch) % cfg.checkpoint_every == 0)
        ):
            save_checkpoint(
                run_dir / "last.pt",
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=cfg,
                best_val_metrics=best_val_metrics,
                metrics_history=history,
                threshold=metrics["threshold"],
                data_provenance=provenance,
                rng_state={"torch": torch.get_rng_state().tolist()},
            )

        if (
            cfg.early_stop_patience
            and cfg.early_stop_patience > 0
            and stalled >= cfg.early_stop_patience
        ):
            break

    final: Dict[str, Any] = {
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_metrics": best_val_metrics,
        "pos_weight": pos_weight,
        "data_provenance": provenance,
        "history": history,
        "run_dir": str(run_dir) if run_dir else None,
    }

    # -- final evaluation of the best checkpoint ------------------------------
    best_path = (run_dir / "best.pt") if run_dir is not None else None
    if best_path is not None and best_path.is_file():
        ck = load_checkpoint(best_path)
        model.load_state_dict(ck["model_state_dict"])
        v = validate_epoch(
            model,
            val_loader,
            cfg,
            pos_weight=pos_weight,
            lambda_aux=cfg.lambda_aux,
        )
        auc = roc_auc(v["targets_np"], v["probabilities"])
        threshold = (
            cfg.threshold
            if cfg.threshold is not None
            else select_threshold(v["targets_np"], v["probabilities"], method="youden")
        )
        final_metrics = binary_metrics(v["targets_np"], v["probabilities"], threshold=threshold)
        final_metrics["roc_auc"] = auc
        final_metrics["pr_auc"] = pr_auc(v["targets_np"], v["probabilities"])
        final["threshold"] = threshold
        final["final_metrics"] = final_metrics
        if run_dir is not None:
            report = {
                "config": cfg.to_dict(),
                "best_val_metrics": best_val_metrics,
                "threshold": threshold,
                "final_metrics": final_metrics,
                "history": history,
                "data_provenance": provenance,
                "pos_weight": pos_weight,
            }
            with open(run_dir / "report.json", "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, default=_default_json)
    return final
