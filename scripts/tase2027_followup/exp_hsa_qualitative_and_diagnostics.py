#!/usr/bin/env python3
"""Deep HSA diagnostic & qualitative analysis on MVTec AD 2 (2-shot, seed 0).

GPU-accelerated single-extraction pass per test image (with per-class resume):
  1. Exact per-arm normal Q99 & global pixel FPR=1% thresholds, plus per-observation Q95/Q99.
  2. Exact 200-bin normalized-score (score / arm_Q99) histograms inside the Fig. 1 / Table IV
     reference HSA band [0.9 * Q99_ref, 1.1 * Q99_ref] for normal vs defect pixels across
     {raw_L23_1120, raw_12obs_mean, scopead_no_pose_1nn, scopead_no_pose_sfe,
      scopead_pre_cq, scopead_full}.
  3. Cross-observation agreement count histograms (k in 0..11 of the other 11 observations
     exceeding their own class normal Q95 and Q99) for normal vs defect pixels in the HSA band,
     plus agreement breakdown by FPR=1% transition outcome (FP->TN, FP->FP, FN->TP, FN->FN,
     TP->TP, TP->FN) for failure-mode diagnosis.
  4. 3x4 (Layer x Resolution) normalized score profiles for normal vs defect pixels in the
     HSA band, plus selection-bias controls (each of the 12 single observations,
     mean11_without_ref, 3layer_1120, L23_4res, 12obs_mean, ScopeAD).
  5. Per-image FPR=1% transition stats for every defective test image, and compact spatial
     caches (.npz) for sheet_metal/007_shift_2 (Fig. 1 sample) plus representative
     success/failure qualitative cases per class.

Development-dataset post-hoc diagnostic analysis (MVTec AD 2 test_public, 2-shot, seed 0).
Normal supports only for fitting/calibration; GT is used solely for evaluation/post-hoc diagnosis.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fmad.evaluation.streaming import (
    StreamingSegmentationAccumulator,
    _CODE_COUNT,
    _label8,
    _ordered_float16_codes,
)
from fmad.methods.PSMA_MR import _read_rgb
from fmad.methods.bayesian_pose_free_energy import saturated_free_energy_chunked
from fmad.methods.multiscale_aggregation_reference_matching import combine_resolution_maps
from fmad.protocol import MethodContext
from scripts.tase2027_followup.exp_cd_hsa_and_size import _accum_trans, _empty_trans, summarize_transitions
from scripts.tase2027_followup.shared import (
    DATASET_CLASSES,
    build_dinov2_backbone,
    build_scopead,
    cuda_cleanup,
    exact_fpr_threshold_f16,
    list_test_samples,
    load_gt_mask,
    make_cached_extract,
    mean_top1p,
    metrics_from_accumulator,
    prelabel_gt,
    resolve_followup_data_root,
    resolve_strict_support,
    scopead_base_config,
    update_acc_fast,
    utc_now_iso,
    write_json_atomic,
    write_provenance_files,
)

LAYERS = (5, 11, 23)
RESOLUTIONS = (448, 672, 896, 1120)
OBS_NAMES = tuple(f"raw_L{l}_{r}" for r in RESOLUTIONS for l in LAYERS)
REF_OBS = "raw_L23_1120"

STAGE_ARMS = (
    "raw_L23_1120",
    "raw_3layer_1120",
    "raw_L23_4res",
    "raw_12obs_mean",
    "scopead_no_pose_1nn",
    "scopead_no_pose_sfe",
    "scopead_pre_cq",
    "scopead_full",
)

DIST_ARMS = (
    "raw_L23_1120",
    "raw_12obs_mean",
    "scopead_no_pose_1nn",
    "scopead_no_pose_sfe",
    "scopead_pre_cq",
    "scopead_full",
)

HIST_BINS = 200
HIST_MIN = 0.0
HIST_MAX = 2.5


def ordered_f16_codes_gpu(t: torch.Tensor) -> torch.Tensor:
    """Bit-exact GPU equivalent of fmad.evaluation.streaming._ordered_float16_codes."""
    f16 = t.to(torch.float16)
    f16 = torch.where(f16 == 0, torch.zeros_like(f16), f16)
    raw = f16.view(torch.uint16).to(torch.int32)
    neg = (raw & 0x8000) != 0
    return torch.where(neg, (~raw) & 0xFFFF, raw ^ 0x8000)


def hist_f16_gpu(t: torch.Tensor) -> np.ndarray:
    if t.numel() == 0:
        return np.zeros(_CODE_COUNT, dtype=np.int64)
    codes = ordered_f16_codes_gpu(t.reshape(-1))
    return torch.bincount(codes, minlength=_CODE_COUNT).cpu().numpy().astype(np.int64)


def bin_norm_scores_gpu(vals: torch.Tensor) -> np.ndarray:
    if vals.numel() == 0:
        return np.zeros(HIST_BINS + 1, dtype=np.int64)
    idx = torch.floor((vals - HIST_MIN) / (HIST_MAX - HIST_MIN) * HIST_BINS).to(torch.int64)
    idx = idx.clamp_(0, HIST_BINS)
    return torch.bincount(idx, minlength=HIST_BINS + 1).cpu().numpy().astype(np.int64)


def quantile_from_f16_hist(hist: np.ndarray, q: float) -> float:
    total = int(hist.sum())
    if total <= 0:
        raise ValueError("Empty histogram")
    target = q * total
    csum = np.cumsum(hist, dtype=np.int64)
    code = int(np.searchsorted(csum, target, side="left"))
    code = min(max(code, 0), _CODE_COUNT - 1)
    raw_u16 = np.uint16(code ^ 0x8000 if (code & 0x8000) else (~code) & 0xFFFF)
    return float(np.array([raw_u16], dtype=np.uint16).view(np.float16)[0])


def auc_from_f16_hists(neg: np.ndarray, pos: np.ndarray) -> float | None:
    n_neg = int(neg.sum())
    n_pos = int(pos.sum())
    if n_neg == 0 or n_pos == 0:
        return None
    cum_neg = np.cumsum(neg, dtype=np.float64) - 0.5 * neg.astype(np.float64)
    return float(100.0 * np.dot(pos.astype(np.float64), cum_neg) / (float(n_neg) * float(n_pos)))


def quantile_from_density_hist(counts: np.ndarray, q: float, lo: float = HIST_MIN, hi: float = HIST_MAX) -> float | None:
    tot = int(counts.sum())
    if tot == 0:
        return None
    edges = np.linspace(lo, hi, HIST_BINS + 1)
    csum = np.cumsum(counts, dtype=np.float64) / float(tot)
    idx = int(np.searchsorted(csum, q, side="left"))
    if idx >= HIST_BINS:
        return float(hi)
    prev = 0.0 if idx == 0 else float(csum[idx - 1])
    frac = (q - prev) / max(float(csum[idx] - prev), 1e-12)
    return float(edges[idx] + frac * (edges[idx + 1] - edges[idx]))


def upsample_grid_gpu(grid_tensor: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return F.interpolate(
        grid_tensor.unsqueeze(0).unsqueeze(0),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]


@torch.inference_mode()
def extract_image_grids(
    m_full: Any,
    m_npsfe: Any,
    m_np1nn: Any,
    img_rgb: np.ndarray,
) -> dict[str, Any]:
    """Extract all 12 raw patch-grid maps and 3 fused resolution-grid sets in ONE forward pass."""
    ext = {r: m_full._extract(img_rgb, r) for r in RESOLUTIONS}

    av_full, vw_full, has_rot_full = None, None, False
    if m_full._bp_rot_gate_open:
        q_pose = ext[int(m_full._bp_pose_res)][0][-1].to(dtype=m_full._bp_store_dtype)
        qm = m_full._compute_pose_misfits(q_pose, excluded_source=None)
        av_full = m_full._select_active_views(qm, excluded_source=None)
        vw_full = m_full._compute_view_weights(av_full, qm, excluded_source=None)
        has_rot_full = any(len(vs) > 1 for vs in av_full)

    raw_grids: dict[str, np.ndarray] = {}
    np1nn_res_grids: list[np.ndarray] = []
    npsfe_res_grids: list[np.ndarray] = []
    full_res_grids: list[np.ndarray] = []

    for res in RESOLUTIONS:
        layers, grid = ext[res]
        st_full = m_full._bp_state[res]
        st_npsfe = m_npsfe._bp_state[res]
        st_np1nn = m_np1nn._bp_state[res]

        sc_np1nn, sc_npsfe, sc_full = [], [], []
        for li, (layer_id, ql) in enumerate(zip(LAYERS, layers, strict=True)):
            tau_1nn = max(m_np1nn.bp_beta * st_np1nn["sigma_cos"][li], 1e-4)
            d1_raw = saturated_free_energy_chunked(
                ql,
                st_np1nn["static_p0"][li],
                st_np1nn["static_lw0"][li],
                tau_1nn,
                1e-12,
                col_offset=None,
                chunk=m_np1nn.bp_chunk,
            )
            raw_grids[f"raw_L{layer_id}_{res}"] = d1_raw.reshape(grid).detach().cpu().numpy().astype(np.float32)
            sc_np1nn.append(d1_raw / st_np1nn["q95"][li])

            tau_sfe = max(m_npsfe.bp_beta * st_npsfe["sigma_cos"][li], 1e-4)
            sfe_np = saturated_free_energy_chunked(
                ql,
                st_npsfe["static_p0"][li],
                st_npsfe["static_lw0"][li],
                tau_sfe,
                m_npsfe.bp_rho0,
                col_offset=None,
                chunk=m_npsfe.bp_chunk,
            )
            sc_npsfe.append(sfe_np / st_npsfe["q95"][li])

            sig_f = st_full["sigma_cos"][li]
            tau_f = max(m_full.bp_beta * sig_f, 1e-4)
            if not has_rot_full or av_full is None:
                pbf, lwf, offb = st_full["static_p0"][li], st_full["static_lw0"][li], None
            else:
                ps = sig_f / m_full._bp_sigma_pose
                pbf, lwf, offb = m_full._assemble_bank(
                    st_full, li, av_full, ps, excluded_source=None, view_weights=vw_full
                )
            sfe_f = saturated_free_energy_chunked(
                ql, pbf, lwf, tau_f, m_full.bp_rho0, col_offset=offb, chunk=m_full.bp_chunk
            )
            sc_full.append(sfe_f / st_full["q95"][li])

        for sc, m_ref, dst in (
            (sc_np1nn, m_np1nn, np1nn_res_grids),
            (sc_npsfe, m_npsfe, npsfe_res_grids),
            (sc_full, m_full, full_res_grids),
        ):
            tok = m_ref._fuse_bp_layers(sc, m_ref._bp_state[res]["spike_tau"])
            dst.append(tok.reshape(grid).detach().cpu().numpy().astype(np.float32))

    return {
        "shape": img_rgb.shape[:2],
        "raw_grids": raw_grids,
        "np1nn_res_grids": np1nn_res_grids,
        "npsfe_res_grids": npsfe_res_grids,
        "full_res_grids": full_res_grids,
    }


@torch.inference_mode()
def reconstruct_maps_gpu(
    cached: dict[str, Any],
    m_full: Any,
    img_rgb: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Reconstruct exact full-resolution 12 raw maps and 8 stage maps directly on GPU."""
    h, w = cached["shape"]
    raw_gpu: dict[str, torch.Tensor] = {}
    for name in OBS_NAMES:
        t = torch.from_numpy(cached["raw_grids"][name]).to(device=device, dtype=torch.float32)
        raw_gpu[name] = upsample_grid_gpu(t, h, w)

    raw_res_means = []
    for res in RESOLUTIONS:
        t_mean = torch.from_numpy(
            np.mean([cached["raw_grids"][f"raw_L{l}_{res}"] for l in LAYERS], axis=0)
        ).to(device=device, dtype=torch.float32)
        raw_res_means.append(upsample_grid_gpu(t_mean, h, w))
    raw_12obs_mean = torch.stack(raw_res_means, dim=0).mean(dim=0)
    raw_3layer_1120 = raw_res_means[-1]
    raw_L23_4res = torch.stack([raw_gpu[f"raw_L23_{r}"] for r in RESOLUTIONS], dim=0).mean(dim=0)

    def fuse_res(grids: list[np.ndarray]) -> torch.Tensor:
        ups = [upsample_grid_gpu(torch.from_numpy(g).to(device=device, dtype=torch.float32), h, w) for g in grids]
        return combine_resolution_maps(ups, mode=m_full.multiscale_aggregation)

    np1nn_t = fuse_res(cached["np1nn_res_grids"])
    npsfe_t = fuse_res(cached["npsfe_res_grids"])
    pre_cq_t = fuse_res(cached["full_res_grids"])
    full_np = m_full._postprocess_prediction(pre_cq_t.cpu().numpy().astype(np.float32), img_rgb).astype(np.float32)
    full_t = torch.from_numpy(full_np).to(device=device, dtype=torch.float32)

    stage_gpu = {
        "raw_L23_1120": raw_gpu["raw_L23_1120"],
        "raw_3layer_1120": raw_3layer_1120,
        "raw_L23_4res": raw_L23_4res,
        "raw_12obs_mean": raw_12obs_mean,
        "scopead_no_pose_1nn": np1nn_t,
        "scopead_no_pose_sfe": npsfe_t,
        "scopead_pre_cq": pre_cq_t,
        "scopead_full": full_t,
    }
    return raw_gpu, stage_gpu


def update_acc_gpu(
    acc: StreamingSegmentationAccumulator,
    score_gpu: torch.Tensor,
    gt_prep: dict[str, Any],
    fg_idx_gpu: torch.Tensor | None,
    fg_weights_gpu: torch.Tensor | None,
) -> None:
    """Bit-exact GPU equivalent of update_acc_fast (zero full-res GPU->CPU transfer)."""
    acc.prediction_map_count += 1
    acc.shape_match_count += 1
    if float(score_gpu.max() - score_gpu.min()) > 0.0:
        acc.nonconstant_prediction_map_count += 1
    codes = ordered_f16_codes_gpu(score_gpu).reshape(-1)
    total = torch.bincount(codes, minlength=_CODE_COUNT).cpu().numpy().astype(np.int64)
    if fg_idx_gpu is not None and fg_idx_gpu.numel() > 0:
        fg_codes = codes[fg_idx_gpu]
        pos = torch.bincount(fg_codes, minlength=_CODE_COUNT).cpu().numpy().astype(np.int64)
        pro_w = torch.bincount(fg_codes, weights=fg_weights_gpu, minlength=_CODE_COUNT).cpu().numpy().astype(np.float64)
    else:
        pos = np.zeros(_CODE_COUNT, dtype=np.int64)
        pro_w = np.zeros(_CODE_COUNT, dtype=np.float64)
    acc.positive += pos
    acc.negative += total - pos
    acc.region_count += gt_prep["region_count"]
    if gt_prep["region_count"]:
        acc.pro_weight += pro_w


def mean_top1p_gpu(t: torch.Tensor) -> float:
    flat = t.reshape(-1)
    k = max(1, int(flat.numel() * 0.01))
    return float(torch.topk(flat, k, sorted=False).values.mean().item())


def downsample_max_edge_tensor(t: torch.Tensor, max_edge: int = 768, is_mask: bool = False) -> np.ndarray:
    h, w = t.shape[:2]
    scale = min(1.0, float(max_edge) / float(max(h, w)))
    if scale < 1.0:
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))
        out = F.interpolate(
            t.float().unsqueeze(0).unsqueeze(0),
            size=(nh, nw),
            mode="nearest" if is_mask else "bilinear",
            align_corners=None if is_mask else False,
        )[0, 0]
    else:
        out = t.float()
    arr = out.cpu().numpy()
    return (arr > 0.5).astype(np.uint8) if is_mask else arr.astype(np.float16)


def save_qualitative_npz(
    path: Path,
    *,
    obj: str,
    image_path: str,
    condition: str,
    gt_t: torch.Tensor,
    raw_gpu: dict[str, torch.Tensor],
    stage_gpu: dict[str, torch.Tensor],
    obs_q95: dict[str, float],
    obs_q99: dict[str, float],
    arm_q99: dict[str, float],
    thr_f16: dict[str, float],
    ref_q99_band: float,
    max_edge: int = 768,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "object": np.array(obj),
        "image_path": np.array(image_path),
        "condition": np.array(condition),
        "orig_hw": np.array(list(gt_t.shape), dtype=np.int32),
        "gt": downsample_max_edge_tensor(gt_t, max_edge=max_edge, is_mask=True),
        "ref_q99_band": np.array(ref_q99_band, dtype=np.float32),
        "obs_names": np.array(OBS_NAMES),
        "obs_q95": np.array([obs_q95[n] for n in OBS_NAMES], dtype=np.float32),
        "obs_q99": np.array([obs_q99[n] for n in OBS_NAMES], dtype=np.float32),
        "raw_stack_norm_q99": np.stack(
            [downsample_max_edge_tensor(raw_gpu[n] / max(obs_q99[n], 1e-6), max_edge=max_edge) for n in OBS_NAMES],
            axis=0,
        ),
        "raw_stack_norm_q95": np.stack(
            [downsample_max_edge_tensor(raw_gpu[n] / max(obs_q95[n], 1e-6), max_edge=max_edge) for n in OBS_NAMES],
            axis=0,
        ),
    }
    for arm in DIST_ARMS:
        payload[f"map_{arm}"] = downsample_max_edge_tensor(stage_gpu[arm], max_edge=max_edge)
        payload[f"q99_{arm}"] = np.array(arm_q99[arm], dtype=np.float32)
        payload[f"thr1p_{arm}"] = np.array(thr_f16[arm], dtype=np.float32)
    np.savez_compressed(path, **payload)


def accum_trans_gpu(
    dst: dict[str, int],
    p_ref: torch.Tensor,
    p_tgt: torch.Tensor,
    gt_b: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> None:
    if mask is not None:
        if not bool(mask.any()):
            return
        pr, pt, gb = p_ref[mask], p_tgt[mask], gt_b[mask]
    else:
        pr, pt, gb = p_ref, p_tgt, gt_b
    nb = ~gb
    dst["FP_to_TN"] += int((nb & pr & (~pt)).sum().item())
    dst["FP_to_FP"] += int((nb & pr & pt).sum().item())
    dst["TN_to_FP"] += int((nb & (~pr) & pt).sum().item())
    dst["TN_to_TN"] += int((nb & (~pr) & (~pt)).sum().item())
    dst["FN_to_TP"] += int((gb & (~pr) & pt).sum().item())
    dst["FN_to_FN"] += int((gb & (~pr) & (~pt)).sum().item())
    dst["TP_to_FN"] += int((gb & pr & (~pt)).sum().item())
    dst["TP_to_TP"] += int((gb & pr & pt).sum().item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shots", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--classes", nargs="+", default=None)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qual_dir = out_dir / "qualitative_cache"
    qual_dir.mkdir(parents=True, exist_ok=True)

    ad2_root = resolve_followup_data_root("mvtec_ad2")
    classes = args.classes if args.classes else list(DATASET_CLASSES["mvtec_ad2"])
    _, rel_manifest = resolve_strict_support("mvtec_ad2", ad2_root, classes[0], args.shots, args.seed)

    write_provenance_files(
        out_dir,
        experiment_id="scopead_hsa_qualitative_and_diagnostics",
        description="Post-hoc HSA distributional, cross-observation agreement, failure-mode, and spatial transition diagnostics on MVTec AD 2 (2-shot, seed 0).",
        config_payload={
            "base_config": scopead_base_config(args.shots),
            "dataset": "mvtec_ad2_test_public",
            "shots": args.shots,
            "seed": args.seed,
            "classes": classes,
            "ref_obs": REF_OBS,
            "band_rule": "0.9 * Q99_ref <= raw_L23_1120 <= 1.1 * Q99_ref (exact exp22 protocol)",
            "hist_bins": HIST_BINS,
            "hist_range": [HIST_MIN, HIST_MAX],
        },
        command_argv=sys.argv,
        device=args.device,
        support_manifests={f"mvtec_ad2_s{args.shots:02d}_seed{args.seed}": rel_manifest},
        data_roots={"mvtec_ad2": str(ad2_root)},
    )

    diag_path = out_dir / "diagnostics.json"
    doc: dict[str, Any] = (
        json.loads(diag_path.read_text())
        if diag_path.exists()
        else {
            "experiment": "scopead_hsa_qualitative_and_diagnostics",
            "dataset": "mvtec_ad2_test_public",
            "shots": args.shots,
            "seed": args.seed,
            "manifest": rel_manifest,
            "ref_obs": REF_OBS,
            "obs_names": list(OBS_NAMES),
            "stage_arms": list(STAGE_ARMS),
            "dist_arms": list(DIST_ARMS),
            "hist_spec": {"n_bins": HIST_BINS, "min": HIST_MIN, "max": HIST_MAX, "last_bin_is_overflow": True},
            "per_class": {},
        }
    )

    device = torch.device(args.device)
    backbone = build_dinov2_backbone(
        device=args.device,
        feature_layers=LAYERS,
        smaller_edge_size=672,
        autocast_dtype="fp16",
        output_device="model",
    )

    for obj in classes:
        if obj in doc["per_class"]:
            print(f"[HSA-DIAG] SKIP cached {obj}", flush=True)
            continue

        cls_t0 = time.time()
        samples = list_test_samples("mvtec_ad2", ad2_root, obj)
        sup_paths, _ = resolve_strict_support("mvtec_ad2", ad2_root, obj, args.shots, args.seed)
        ctx = MethodContext(object_name=obj, seed=args.seed, resolution=None, masking=False, rotation=False)

        fit_cache: dict = {}
        m_full = build_scopead(backbone, shots=args.shots, device=args.device)
        m_npsfe = build_scopead(
            backbone, shots=args.shots, device=args.device, overrides={"bp_num_views": 1, "bp_cls_gate_eta": 0.0}
        )
        m_np1nn = build_scopead(
            backbone,
            shots=args.shots,
            device=args.device,
            overrides={"bp_num_views": 1, "bp_cls_gate_eta": 0.0, "bp_rho0": 1e-12},
        )
        for m in (m_full, m_npsfe, m_np1nn):
            orig_ext = make_cached_extract(m, fit_cache)
            m.fit(sup_paths, ctx)
            m._extract = orig_ext
        fit_cache.clear()
        cuda_cleanup()
        print(f"[HSA-DIAG] {obj}: fit done in {time.time() - cls_t0:.1f}s ({len(samples)} test images)", flush=True)

        # Pass 1: ONE DINOv2 extraction per test image; GPU histograms; tiny patch grids cached in CPU RAM
        accs = {a: StreamingSegmentationAccumulator(max_fpr=0.05) for a in STAGE_ARMS}
        obs_norm_hists = {n: np.zeros(_CODE_COUNT, dtype=np.int64) for n in OBS_NAMES}
        img_labels: list[int] = []
        img_scores: dict[str, list[float]] = {a: [] for a in STAGE_ARMS}
        ref_norm_sub: list[np.ndarray] = []
        cached_grids: list[dict[str, Any]] = []
        parity_max_abs_diff = 0.0
        p1_t0 = time.time()

        for idx, sample in enumerate(samples):
            img_rgb = _read_rgb(sample.image_path)
            cg = extract_image_grids(m_full, m_npsfe, m_np1nn, img_rgb)
            raw_gpu, stage_gpu = reconstruct_maps_gpu(cg, m_full, img_rgb, device)

            if idx == 0:
                off_map, _ = m_full.predict(sample.image_path)
                parity_max_abs_diff = float(np.max(np.abs(off_map - stage_gpu["scopead_full"].cpu().numpy())))
                assert parity_max_abs_diff < 1e-4, f"Parity failed on {obj}: {parity_max_abs_diff}"

            gt = load_gt_mask(sample.mask_path, cg["shape"])
            gt_prep = prelabel_gt(gt)
            gt_b_gpu = torch.from_numpy(gt.astype(bool)).to(device=device)
            nmask_gpu = ~gt_b_gpu
            fg_idx_gpu = (
                torch.from_numpy(gt_prep["fg_idx"]).to(device=device, dtype=torch.int64)
                if len(gt_prep["fg_idx"])
                else None
            )
            fg_w_gpu = (
                torch.from_numpy(gt_prep["fg_weights"]).to(device=device, dtype=torch.float64)
                if gt_prep["fg_weights"] is not None
                else None
            )
            img_labels.append(sample.label)

            for a in STAGE_ARMS:
                update_acc_gpu(accs[a], stage_gpu[a], gt_prep, fg_idx_gpu, fg_w_gpu)
                img_scores[a].append(mean_top1p_gpu(stage_gpu[a]))
            for n in OBS_NAMES:
                obs_norm_hists[n] += hist_f16_gpu(raw_gpu[n][nmask_gpu])
            ref_norm_sub.append(raw_gpu[REF_OBS][nmask_gpu][::100].cpu().numpy().astype(np.float32))
            cached_grids.append(cg)

            if (idx + 1) % 40 == 0 or (idx + 1) == len(samples):
                dt = time.time() - p1_t0
                print(
                    f"[HSA-DIAG] {obj}: pass1 {idx + 1}/{len(samples)} ({dt:.1f}s, {dt / (idx + 1):.2f}s/img)",
                    flush=True,
                )

        # Exact thresholds & quantiles from Pass 1
        full_metrics = {
            a: {
                k: round(v, 4)
                for k, v in metrics_from_accumulator(accs[a], img_labels, img_scores[a]).items()
                if k in ("aupro_0_05", "pauroc_0_05", "iauroc", "pro_at_fpr_0_01", "recall_at_fpr_0_01")
            }
            for a in STAGE_ARMS
        }
        obs_q95 = {n: quantile_from_f16_hist(obs_norm_hists[n], 0.95) for n in OBS_NAMES}
        obs_q99 = {n: quantile_from_f16_hist(obs_norm_hists[n], 0.99) for n in OBS_NAMES}
        arm_q99 = {a: quantile_from_f16_hist(accs[a].negative, 0.99) for a in STAGE_ARMS}
        thr_info = {a: exact_fpr_threshold_f16(accs[a].negative, target_fpr=0.01) for a in STAGE_ARMS}
        thr_codes = {a: int(thr_info[a]["threshold_code"]) for a in STAGE_ARMS}
        thr_f16 = {a: float(thr_info[a]["threshold_f16"]) for a in STAGE_ARMS}

        ref_q99_band = float(np.quantile(np.concatenate(ref_norm_sub), 0.99))
        band_lo, band_hi = 0.9 * ref_q99_band, 1.1 * ref_q99_band

        # Pass 2: GPU reconstruction from tiny cached grids -> exact HSA diagnostics
        p2_t0 = time.time()
        dist_hists_norm = {a: np.zeros(HIST_BINS + 1, dtype=np.int64) for a in DIST_ARMS}
        dist_hists_def = {a: np.zeros(HIST_BINS + 1, dtype=np.int64) for a in DIST_ARMS}
        dist_sum_norm = {a: 0.0 for a in DIST_ARMS}
        dist_sum_def = {a: 0.0 for a in DIST_ARMS}
        normal_below_0p9 = {a: 0 for a in DIST_ARMS}
        defect_above_1p0 = {a: 0 for a in DIST_ARMS}

        agree_q95_norm = np.zeros(12, dtype=np.int64)
        agree_q95_def = np.zeros(12, dtype=np.int64)
        agree_q99_norm = np.zeros(12, dtype=np.int64)
        agree_q99_def = np.zeros(12, dtype=np.int64)

        trans_outcomes = ("FP_to_TN", "FP_to_FP", "TN_to_FP", "TN_to_TN", "FN_to_TP", "FN_to_FN", "TP_to_FN", "TP_to_TP")
        agree_q95_by_outcome = {k: np.zeros(12, dtype=np.int64) for k in trans_outcomes}
        agree_q99_by_outcome = {k: np.zeros(12, dtype=np.int64) for k in trans_outcomes}

        obs_profile_norm_sum = {n: 0.0 for n in OBS_NAMES}
        obs_profile_def_sum = {n: 0.0 for n in OBS_NAMES}
        auc_targets = list(OBS_NAMES) + ["mean11_without_ref"] + [a for a in STAGE_ARMS if a != REF_OBS]
        band_auc_hists = {t: [np.zeros(_CODE_COUNT, dtype=np.int64), np.zeros(_CODE_COUNT, dtype=np.int64)] for t in auc_targets}

        trans_targets = ("raw_3layer_1120", "raw_L23_4res", "raw_12obs_mean", "scopead_no_pose_1nn", "scopead_no_pose_sfe", "scopead_pre_cq", "scopead_full")
        trans_band = {t: _empty_trans() for t in trans_targets}
        trans_full = {t: _empty_trans() for t in trans_targets}

        band_norm_px = 0
        band_def_px = 0
        total_norm_px = 0
        total_def_px = 0
        per_image_bad: list[dict[str, Any]] = []

        for idx, sample in enumerate(samples):
            img_rgb = _read_rgb(sample.image_path)
            raw_gpu, stage_gpu = reconstruct_maps_gpu(cached_grids[idx], m_full, img_rgb, device)
            gt = load_gt_mask(sample.mask_path, cached_grids[idx]["shape"])
            gt_b = torch.from_numpy(gt.astype(bool)).to(device=device)
            nb = ~gt_b
            total_norm_px += int(nb.sum().item())
            total_def_px += int(gt_b.sum().item())

            ref_t = raw_gpu[REF_OBS]
            in_band = (ref_t >= band_lo) & (ref_t <= band_hi)
            bn = in_band & nb
            bd = in_band & gt_b
            n_bn = int(bn.sum().item())
            n_bd = int(bd.sum().item())
            band_norm_px += n_bn
            band_def_px += n_bd

            preds_1p = {a: (ordered_f16_codes_gpu(stage_gpu[a]) >= thr_codes[a]) for a in STAGE_ARMS}

            for tgt in trans_targets:
                accum_trans_gpu(trans_full[tgt], preds_1p[REF_OBS], preds_1p[tgt], gt_b, mask=None)
                if n_bn or n_bd:
                    accum_trans_gpu(trans_band[tgt], preds_1p[REF_OBS], preds_1p[tgt], gt_b, mask=in_band)

            if n_bn or n_bd:
                for a in DIST_ARMS:
                    q99_a = max(arm_q99[a], 1e-6)
                    if n_bn:
                        zn = stage_gpu[a][bn] / q99_a
                        dist_hists_norm[a] += bin_norm_scores_gpu(zn)
                        dist_sum_norm[a] += float(zn.sum(dtype=torch.float64).item())
                        normal_below_0p9[a] += int((zn < 0.9).sum().item())
                    if n_bd:
                        zd = stage_gpu[a][bd] / q99_a
                        dist_hists_def[a] += bin_norm_scores_gpu(zd)
                        dist_sum_def[a] += float(zd.sum(dtype=torch.float64).item())
                        defect_above_1p0[a] += int((zd >= 1.0).sum().item())

                k95_bn = torch.zeros(n_bn, dtype=torch.int64, device=device)
                k95_bd = torch.zeros(n_bd, dtype=torch.int64, device=device)
                k99_bn = torch.zeros(n_bn, dtype=torch.int64, device=device)
                k99_bd = torch.zeros(n_bd, dtype=torch.int64, device=device)
                sum11_bn = torch.zeros(n_bn, dtype=torch.float32, device=device)
                sum11_bd = torch.zeros(n_bd, dtype=torch.float32, device=device)

                for n in OBS_NAMES:
                    arr_n = raw_gpu[n]
                    q99_n = max(obs_q99[n], 1e-6)
                    if n_bn:
                        vn = arr_n[bn]
                        obs_profile_norm_sum[n] += float((vn / q99_n).sum(dtype=torch.float64).item())
                        band_auc_hists[n][0] += hist_f16_gpu(vn)
                        if n != REF_OBS:
                            k95_bn += (vn >= obs_q95[n]).to(torch.int64)
                            k99_bn += (vn >= obs_q99[n]).to(torch.int64)
                            sum11_bn += vn
                    if n_bd:
                        vd = arr_n[bd]
                        obs_profile_def_sum[n] += float((vd / q99_n).sum(dtype=torch.float64).item())
                        band_auc_hists[n][1] += hist_f16_gpu(vd)
                        if n != REF_OBS:
                            k95_bd += (vd >= obs_q95[n]).to(torch.int64)
                            k99_bd += (vd >= obs_q99[n]).to(torch.int64)
                            sum11_bd += vd

                if n_bn:
                    agree_q95_norm += torch.bincount(k95_bn, minlength=12).cpu().numpy().astype(np.int64)
                    agree_q99_norm += torch.bincount(k99_bn, minlength=12).cpu().numpy().astype(np.int64)
                    band_auc_hists["mean11_without_ref"][0] += hist_f16_gpu(sum11_bn / 11.0)
                    pr_n = preds_1p[REF_OBS][bn]
                    ps_n = preds_1p["scopead_pre_cq"][bn]
                    for name, m in (
                        ("FP_to_TN", pr_n & (~ps_n)),
                        ("FP_to_FP", pr_n & ps_n),
                        ("TN_to_FP", (~pr_n) & ps_n),
                        ("TN_to_TN", (~pr_n) & (~ps_n)),
                    ):
                        if bool(m.any()):
                            agree_q95_by_outcome[name] += torch.bincount(k95_bn[m], minlength=12).cpu().numpy().astype(np.int64)
                            agree_q99_by_outcome[name] += torch.bincount(k99_bn[m], minlength=12).cpu().numpy().astype(np.int64)
                if n_bd:
                    agree_q95_def += torch.bincount(k95_bd, minlength=12).cpu().numpy().astype(np.int64)
                    agree_q99_def += torch.bincount(k99_bd, minlength=12).cpu().numpy().astype(np.int64)
                    band_auc_hists["mean11_without_ref"][1] += hist_f16_gpu(sum11_bd / 11.0)
                    pr_d = preds_1p[REF_OBS][bd]
                    ps_d = preds_1p["scopead_pre_cq"][bd]
                    for name, m in (
                        ("FN_to_TP", (~pr_d) & ps_d),
                        ("FN_to_FN", (~pr_d) & (~ps_d)),
                        ("TP_to_FN", pr_d & (~ps_d)),
                        ("TP_to_TP", pr_d & ps_d),
                    ):
                        if bool(m.any()):
                            agree_q95_by_outcome[name] += torch.bincount(k95_bd[m], minlength=12).cpu().numpy().astype(np.int64)
                            agree_q99_by_outcome[name] += torch.bincount(k99_bd[m], minlength=12).cpu().numpy().astype(np.int64)

                for a in STAGE_ARMS:
                    if a == REF_OBS:
                        continue
                    if n_bn:
                        band_auc_hists[a][0] += hist_f16_gpu(stage_gpu[a][bn])
                    if n_bd:
                        band_auc_hists[a][1] += hist_f16_gpu(stage_gpu[a][bd])

            if sample.label == 1 and gt.any():
                labels, rcount = _label8(gt.astype(bool))
                img_pro = {}
                for a in ("raw_L23_1120", "raw_12obs_mean", "scopead_pre_cq", "scopead_full"):
                    p_cpu = preds_1p[a].cpu().numpy()
                    ovs = [float(p_cpu[labels == r].mean()) for r in range(1, rcount + 1)]
                    img_pro[a] = round(100.0 * float(np.mean(ovs)), 2)
                tr_img = _empty_trans()
                accum_trans_gpu(tr_img, preds_1p[REF_OBS], preds_1p["scopead_pre_cq"], gt_b, mask=None)
                img_fpr_ref = round(100.0 * float(preds_1p[REF_OBS][nb].float().mean().item()), 3)
                img_fpr_scope = round(100.0 * float(preds_1p["scopead_pre_cq"][nb].float().mean().item()), 3)
                per_image_bad.append({
                    "idx": idx,
                    "stem": Path(sample.image_path).stem,
                    "image_path": sample.image_path,
                    "condition": sample.condition,
                    "defect_pixels": int(gt.sum()),
                    "region_count": int(rcount),
                    "band_defect_pixels": n_bd,
                    "band_normal_pixels": n_bn,
                    "pro_at_1p": img_pro,
                    "fpr_ref_pct": img_fpr_ref,
                    "fpr_scope_pct": img_fpr_scope,
                    "transitions_ref_to_scopead": tr_img,
                })

        print(f"[HSA-DIAG] {obj}: pass2 done in {time.time() - p2_t0:.1f}s", flush=True)

        # Save representative qualitative caches
        save_indices: dict[int, str] = {}
        if obj == "sheet_metal":
            for rec in per_image_bad:
                if rec["stem"] == "007_shift_2":
                    save_indices[rec["idx"]] = "fig1_revisit"
        if per_image_bad:
            best_rec = max(
                per_image_bad,
                key=lambda r: (
                    (r["pro_at_1p"]["scopead_pre_cq"] - r["pro_at_1p"]["raw_L23_1120"])
                    + 5.0 * max(0.0, r["fpr_ref_pct"] - r["fpr_scope_pct"])
                    + (15.0 if r["pro_at_1p"]["scopead_pre_cq"] > r["pro_at_1p"]["raw_12obs_mean"] + 5.0 else 0.0)
                ),
            )
            save_indices.setdefault(best_rec["idx"], "best_recovery")
            # Also cache best ScopeAD-over-12mean jump (shows SFE/pose benefit!)
            best_sfe = max(
                per_image_bad,
                key=lambda r: (r["pro_at_1p"]["scopead_pre_cq"] - r["pro_at_1p"]["raw_12obs_mean"]),
            )
            save_indices.setdefault(best_sfe["idx"], "best_scopead_over_12m")
            worst_rec = min(
                per_image_bad,
                key=lambda r: (
                    r["pro_at_1p"]["scopead_pre_cq"] - r["pro_at_1p"]["raw_L23_1120"]
                    if r["pro_at_1p"]["raw_L23_1120"] > 15.0
                    else r["pro_at_1p"]["scopead_pre_cq"] - 100.0
                ),
            )
            save_indices.setdefault(worst_rec["idx"], "failure_or_tradeoff")

        saved_qual_files: list[dict[str, Any]] = []
        for s_idx, tag in save_indices.items():
            sample = samples[s_idx]
            img_rgb = _read_rgb(sample.image_path)
            raw_gpu, stage_gpu = reconstruct_maps_gpu(cached_grids[s_idx], m_full, img_rgb, device)
            gt = load_gt_mask(sample.mask_path, cached_grids[s_idx]["shape"])
            gt_t = torch.from_numpy(gt.astype(np.float32)).to(device=device)
            fname = f"{obj}_{Path(sample.image_path).stem}_{tag}.npz"
            save_qualitative_npz(
                qual_dir / fname,
                obj=obj,
                image_path=sample.image_path,
                condition=sample.condition,
                gt_t=gt_t,
                raw_gpu=raw_gpu,
                stage_gpu=stage_gpu,
                obs_q95=obs_q95,
                obs_q99=obs_q99,
                arm_q99=arm_q99,
                thr_f16=thr_f16,
                ref_q99_band=ref_q99_band,
            )
            saved_qual_files.append({"tag": tag, "stem": Path(sample.image_path).stem, "file": fname})

        band_auroc = {t: (round(v, 4) if (v := auc_from_f16_hists(band_auc_hists[t][0], band_auc_hists[t][1])) is not None else None) for t in auc_targets}
        dist_summary = {}
        for a in DIST_ARMS:
            dist_summary[a] = {
                "normal_hist": dist_hists_norm[a].tolist(),
                "defect_hist": dist_hists_def[a].tolist(),
                "normal_mean_over_q99": round(dist_sum_norm[a] / max(band_norm_px, 1), 4),
                "defect_mean_over_q99": round(dist_sum_def[a] / max(band_def_px, 1), 4),
                "normal_median_over_q99": quantile_from_density_hist(dist_hists_norm[a], 0.5),
                "defect_median_over_q99": quantile_from_density_hist(dist_hists_def[a], 0.5),
                "normal_below_0p9_pct": round(100.0 * normal_below_0p9[a] / max(band_norm_px, 1), 4),
                "defect_above_1p0_pct": round(100.0 * defect_above_1p0[a] / max(band_def_px, 1), 4),
            }

        def mean_k(counts: np.ndarray) -> float | None:
            tot = int(counts.sum())
            return round(float(np.dot(np.arange(12), counts) / tot), 4) if tot > 0 else None

        doc["per_class"][obj] = {
            "parity_full_max_abs_diff": parity_max_abs_diff,
            "rot_gate_open": bool(m_full._bp_rot_gate_open),
            "ref_q99_band": round(ref_q99_band, 6),
            "total_normal_pixels": total_norm_px,
            "total_defect_pixels": total_def_px,
            "band_normal_pixels": band_norm_px,
            "band_defect_pixels": band_def_px,
            "band_defect_inclusion_pct": round(100.0 * band_def_px / max(total_def_px, 1), 4),
            "full_image_metrics": full_metrics,
            "arm_q99": {a: round(v, 6) for a, v in arm_q99.items()},
            "obs_q95": {n: round(v, 6) for n, v in obs_q95.items()},
            "obs_q99": {n: round(v, 6) for n, v in obs_q99.items()},
            "fpr_1pct_thresholds": thr_info,
            "band_auroc": band_auroc,
            "dist_in_band": dist_summary,
            "agreement_in_band": {
                "q95_normal_counts": agree_q95_norm.tolist(),
                "q95_defect_counts": agree_q95_def.tolist(),
                "q99_normal_counts": agree_q99_norm.tolist(),
                "q99_defect_counts": agree_q99_def.tolist(),
                "q95_normal_mean": mean_k(agree_q95_norm),
                "q95_defect_mean": mean_k(agree_q95_def),
                "q99_normal_mean": mean_k(agree_q99_norm),
                "q99_defect_mean": mean_k(agree_q99_def),
                "by_outcome_q95_counts": {k: v.tolist() for k, v in agree_q95_by_outcome.items()},
                "by_outcome_q99_counts": {k: v.tolist() for k, v in agree_q99_by_outcome.items()},
                "by_outcome_q95_mean": {k: mean_k(v) for k, v in agree_q95_by_outcome.items()},
                "by_outcome_q99_mean": {k: mean_k(v) for k, v in agree_q99_by_outcome.items()},
            },
            "obs_profile_in_band": {
                n: {
                    "normal_mean_over_q99": round(obs_profile_norm_sum[n] / max(band_norm_px, 1), 4),
                    "defect_mean_over_q99": round(obs_profile_def_sum[n] / max(band_def_px, 1), 4),
                }
                for n in OBS_NAMES
            },
            "transitions_in_band_at_fpr1pct": {t: summarize_transitions(trans_band[t]) for t in trans_targets},
            "transitions_full_image_at_fpr1pct": {t: summarize_transitions(trans_full[t]) for t in trans_targets},
            "saved_qualitative_files": saved_qual_files,
            "per_image_bad": per_image_bad,
        }

        write_json_atomic(diag_path, doc)
        elapsed = time.time() - cls_t0
        print(
            f"[HSA-DIAG] DONE {obj:12s} ({elapsed:5.1f}s) | "
            f"bandAUROC: ref={band_auroc[REF_OBS]:.1f} mean11={band_auroc['mean11_without_ref']:.1f} "
            f"12m={band_auroc['raw_12obs_mean']:.1f} preCQ={band_auroc['scopead_pre_cq']:.1f} | "
            f"agreeQ95(N vs D): {mean_k(agree_q95_norm):.2f} vs {mean_k(agree_q95_def):.2f} | "
            f"AUPRO(preCQ)={full_metrics['scopead_pre_cq']['aupro_0_05']:.2f}",
            flush=True,
        )

        cached_grids.clear()
        del m_full, m_npsfe, m_np1nn
        cuda_cleanup()

    # Compute macro summaries across all classes
    cls_entries = [doc["per_class"][c] for c in classes]
    macro_band_auroc = {}
    for t in list(OBS_NAMES) + ["mean11_without_ref"] + [a for a in STAGE_ARMS if a != REF_OBS]:
        vals = [e["band_auroc"][t] for e in cls_entries if e["band_auroc"][t] is not None]
        macro_band_auroc[t] = round(float(np.mean(vals)), 4) if vals else None

    other_single_aucs = [macro_band_auroc[n] for n in OBS_NAMES if n != REF_OBS and macro_band_auroc[n] is not None]

    macro_dist = {}
    for a in DIST_ARMS:
        norm_pdf = np.mean(
            [np.asarray(e["dist_in_band"][a]["normal_hist"], dtype=np.float64) / max(e["band_normal_pixels"], 1) for e in cls_entries],
            axis=0,
        )
        def_pdf = np.mean(
            [np.asarray(e["dist_in_band"][a]["defect_hist"], dtype=np.float64) / max(e["band_defect_pixels"], 1) for e in cls_entries],
            axis=0,
        )
        macro_dist[a] = {
            "class_equal_normal_pmf": [round(float(x), 6) for x in norm_pdf],
            "class_equal_defect_pmf": [round(float(x), 6) for x in def_pdf],
            "normal_mean_over_q99": round(float(np.mean([e["dist_in_band"][a]["normal_mean_over_q99"] for e in cls_entries])), 4),
            "defect_mean_over_q99": round(float(np.mean([e["dist_in_band"][a]["defect_mean_over_q99"] for e in cls_entries])), 4),
            "normal_median_over_q99": round(float(np.mean([e["dist_in_band"][a]["normal_median_over_q99"] for e in cls_entries])), 4),
            "defect_median_over_q99": round(float(np.mean([e["dist_in_band"][a]["defect_median_over_q99"] for e in cls_entries])), 4),
            "normal_below_0p9_pct": round(float(np.mean([e["dist_in_band"][a]["normal_below_0p9_pct"] for e in cls_entries])), 4),
            "defect_above_1p0_pct": round(float(np.mean([e["dist_in_band"][a]["defect_above_1p0_pct"] for e in cls_entries])), 4),
        }

    def class_equal_pmf(key: str) -> list[float]:
        arrs = []
        for e in cls_entries:
            c = np.asarray(e["agreement_in_band"][key], dtype=np.float64)
            s = c.sum()
            if s > 0:
                arrs.append(c / s)
        return [round(float(x), 6) for x in np.mean(arrs, axis=0)]

    outcomes = ("FP_to_TN", "FP_to_FP", "TN_to_FP", "TN_to_TN", "FN_to_TP", "FN_to_FN", "TP_to_FN", "TP_to_TP")
    macro_outcome_q95 = {}
    macro_outcome_q99 = {}
    for oc in outcomes:
        v95 = [e["agreement_in_band"]["by_outcome_q95_mean"][oc] for e in cls_entries if e["agreement_in_band"]["by_outcome_q95_mean"][oc] is not None]
        v99 = [e["agreement_in_band"]["by_outcome_q99_mean"][oc] for e in cls_entries if e["agreement_in_band"]["by_outcome_q99_mean"][oc] is not None]
        macro_outcome_q95[oc] = round(float(np.mean(v95)), 4) if v95 else None
        macro_outcome_q99[oc] = round(float(np.mean(v99)), 4) if v99 else None

    macro_obs_profile = {
        n: {
            "normal_mean_over_q99": round(float(np.mean([e["obs_profile_in_band"][n]["normal_mean_over_q99"] for e in cls_entries])), 4),
            "defect_mean_over_q99": round(float(np.mean([e["obs_profile_in_band"][n]["defect_mean_over_q99"] for e in cls_entries])), 4),
        }
        for n in OBS_NAMES
    }

    macro_trans_band = {}
    for tgt in ("raw_3layer_1120", "raw_L23_4res", "raw_12obs_mean", "scopead_no_pose_1nn", "scopead_no_pose_sfe", "scopead_pre_cq", "scopead_full"):
        rkeys = list(cls_entries[0]["transitions_in_band_at_fpr1pct"][tgt]["rates_pct"].keys())
        macro_trans_band[tgt] = {
            rk: round(float(np.mean([e["transitions_in_band_at_fpr1pct"][tgt]["rates_pct"][rk] for e in cls_entries if e["transitions_in_band_at_fpr1pct"][tgt]["rates_pct"][rk] is not None])), 4)
            for rk in rkeys
        }

    doc["macro"] = {
        "band_auroc": macro_band_auroc,
        "other_11_single_obs_band_auroc_mean": round(float(np.mean(other_single_aucs)), 4),
        "other_11_single_obs_band_auroc_min": round(float(np.min(other_single_aucs)), 4),
        "other_11_single_obs_band_auroc_max": round(float(np.max(other_single_aucs)), 4),
        "full_image_metrics": {
            a: {
                mk: round(float(np.mean([e["full_image_metrics"][a][mk] for e in cls_entries])), 4)
                for mk in ("aupro_0_05", "pauroc_0_05", "iauroc", "pro_at_fpr_0_01", "recall_at_fpr_0_01")
            }
            for a in STAGE_ARMS
        },
        "dist_in_band": macro_dist,
        "agreement_in_band": {
            "q95_normal_pmf": class_equal_pmf("q95_normal_counts"),
            "q95_defect_pmf": class_equal_pmf("q95_defect_counts"),
            "q99_normal_pmf": class_equal_pmf("q99_normal_counts"),
            "q99_defect_pmf": class_equal_pmf("q99_defect_counts"),
            "q95_normal_mean": round(float(np.mean([e["agreement_in_band"]["q95_normal_mean"] for e in cls_entries])), 4),
            "q95_defect_mean": round(float(np.mean([e["agreement_in_band"]["q95_defect_mean"] for e in cls_entries])), 4),
            "q99_normal_mean": round(float(np.mean([e["agreement_in_band"]["q99_normal_mean"] for e in cls_entries])), 4),
            "q99_defect_mean": round(float(np.mean([e["agreement_in_band"]["q99_defect_mean"] for e in cls_entries])), 4),
            "by_outcome_q95_mean": macro_outcome_q95,
            "by_outcome_q99_mean": macro_outcome_q99,
        },
        "obs_profile_in_band": macro_obs_profile,
        "transitions_in_band_at_fpr1pct_class_mean": macro_trans_band,
        "elapsed_sec": round(time.time() - t0, 2),
        "completed_utc": utc_now_iso(),
    }
    write_json_atomic(diag_path, doc)
    print(f"[HSA-DIAG] COMPLETED all {len(classes)} classes in {time.time() - t0:.1f}s -> {diag_path}", flush=True)


if __name__ == "__main__":
    main()
