#!/usr/bin/env python3
"""Extract genuine FP16 ScopeAD (BP-SFE) intermediate maps and LSO statistics
for the MVTec AD 2 walnuts 16-shot overview figure (query 006_shift_2.png).

Saves compressed cache to PaperWorks/TASE-2027/figures/source/overview_v3/
so draw_overview_v3.py can iterate rapidly without re-running the backbone.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import fmad.backbones.dinov2  # noqa: F401
from fmad.methods import register_methods
from fmad.methods.PSMA_MR import _read_rgb
from fmad.methods.bayesian_pose_free_energy import saturated_free_energy_chunked
from fmad.registry import BACKBONE_REGISTRY, METHOD_REGISTRY


def main() -> None:
    t0 = time.time()
    out_dir = REPO / "PaperWorks/TASE-2027/figures/source/overview_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(
        (REPO / "configs/benchmarks/bp_sfe_full_20261122/ad2_bp_sfe_s16.yaml").read_text()
    )
    manifest = json.loads((REPO / "configs/methods/VOID_support_2.json").read_text())
    supports = manifest["walnuts"]
    query_path = Path("/home/hun/Volume/DATA/mvtec_ad_2/walnuts/test_public/bad/006_shift_2.png")
    gt_path = Path("/home/hun/Volume/DATA/mvtec_ad_2/walnuts/test_public/ground_truth/bad/006_shift_2_mask.png")

    register_methods("bayesian_pose_free_energy")

    bcfg = cfg["backbone_config"]
    backbone = BACKBONE_REGISTRY.get("dinov2_vitl14")(
        model_name="dinov2_vitl14",
        device="cuda:0",
        smaller_edge_size=int(bcfg["smaller_edge_size"]),
        feature_layers=list(bcfg["feature_layers"]),
        feature_output_device=bcfg["feature_output_device"],
        inference_autocast_dtype=bcfg["inference_autocast_dtype"],
    )
    mcfg = dict(cfg["method_config"])
    mcfg["device"] = "cuda:0"
    mcfg["backbone"] = "dinov2_vitl14"
    model = METHOD_REGISTRY.get("bayesian_pose_free_energy")(backbone, mcfg)

    print(f"[1/3] Fitting {len(supports)}-shot walnuts BP-SFE (FP16)...", flush=True)
    model.fit(supports, context={"seed": 0, "object": "walnuts"})
    print(f"      Fitted in {time.time() - t0:.1f}s | rot_gate_open={model._bp_rot_gate_open} "
          f"| min_sup_ratio={model._bp_min_sup_ratio:.4f}", flush=True)

    # Load query image
    rgb_full = _read_rgb(str(query_path))
    H, W = rgb_full.shape[:2]
    print(f"[2/3] Predicting query {query_path.name} ({W}x{H})...", flush=True)

    # Run full prediction via official path to verify exact final map & score
    pred_map_official, img_score_official = model.predict(str(query_path))

    # Now extract exact per-layer z_m, per-resolution S_r, and raw pre-fill A
    ext_cache = {}
    active_views = None
    view_weights = None
    has_rot = False
    if model._bp_rot_gate_open:
        ext_cache[model._bp_pose_res] = model._extract(rgb_full, model._bp_pose_res)
        q_pose = ext_cache[model._bp_pose_res][0][-1].to(dtype=model._bp_store_dtype)
        q_misfits = model._compute_pose_misfits(q_pose, excluded_source=None)
        active_views = model._select_active_views(q_misfits, excluded_source=None)
        view_weights = model._compute_view_weights(active_views, q_misfits, excluded_source=None)
        has_rot = any(len(vs) > 1 for vs in active_views)

    # Target cache resolution (keep crisp aspect ratio ~600px wide for high-DPI figures)
    out_w = 600
    out_h = round(out_w * H / W)
    # Native pixel recorded in CHANGES.md: (x=534, y=1522)
    px_x, px_y = 534, 1522

    npz_dict: dict[str, np.ndarray] = {}
    rgb_small = np.asarray(Image.fromarray(rgb_full).resize((out_w, out_h), Image.LANCZOS))
    npz_dict["rgb"] = rgb_small
    if gt_path.exists():
        gt_full = np.asarray(Image.open(gt_path).convert("L"))
        npz_dict["gt"] = np.asarray(Image.fromarray(gt_full).resize((out_w, out_h), Image.NEAREST))

    # Save crisp support thumbnails
    for si in range(len(supports)):
        sim = Image.open(supports[si]).convert("RGB").resize((320, round(320 * H / W)), Image.LANCZOS)
        npz_dict[f"support_{si}"] = np.asarray(sim)

    maps_full = []
    pixel_z = {}
    pixel_S = {}
    dist_hist = {}
    stats_meta = {}

    for resolution in model.resolutions:
        st = model._bp_state[resolution]
        layers, grid = ext_cache[resolution] if resolution in ext_cache else model._extract(rgb_full, resolution)
        z_list = []
        for li, (layer_id, q_l) in enumerate(zip(model.layers, layers)):
            sigma_l = st["sigma_cos"][li]
            tau = max(model.bp_beta * sigma_l, 1e-4)
            q95 = float(st["q95"][li])
            if not has_rot or active_views is None:
                pb, lwb, offb = st["static_p0"][li], st["static_lw0"][li], None
            else:
                pen_scale = sigma_l / model._bp_sigma_pose
                pb, lwb, offb = model._assemble_bank(
                    st, li, active_views, pen_scale, excluded_source=None, view_weights=view_weights
                )
            raw_s = saturated_free_energy_chunked(
                q_l, pb, lwb, tau, model.bp_rho0, col_offset=offb, chunk=model.bp_chunk
            )
            z_tok = raw_s / q95
            z_list.append(z_tok)

            z_native = F.interpolate(
                z_tok.reshape(1, 1, *grid), size=(H, W), mode="bilinear", align_corners=False
            )[0, 0]
            pixel_z[f"L{layer_id}_r{resolution}"] = float(z_native[px_y, px_x].item())

            if resolution == 672:
                z_small = F.interpolate(
                    z_tok.reshape(1, 1, *grid), size=(out_h, out_w), mode="bilinear", align_corners=False
                )[0, 0].detach().cpu().numpy().astype(np.float32)
                npz_dict[f"z_L{layer_id}_r{resolution}"] = z_small

            # Save genuine LSO support energy histogram for reference calibration plot
            sample = model.tails[resolution][li]["sample"].numpy()
            qs = np.quantile(sample, [0.01, 0.5, 0.95, 0.995]).tolist()
            # Smooth histogram over [0, 1.35 * q99.5]
            hi = float(max(qs[3] * 1.25, q95 * 1.45))
            bins = np.linspace(0.0, hi, 81)
            hist, edges = np.histogram(sample, bins=bins, density=True)
            dist_hist[f"L{layer_id}_r{resolution}"] = {
                "edges": edges.tolist(),
                "density": hist.tolist(),
                "q95": q95,
                "sigma": float(sigma_l),
                "tau": float(tau),
                "median": float(qs[1]),
            }
            stats_meta[f"L{layer_id}_r{resolution}"] = {
                "sigma": round(float(sigma_l), 5),
                "tau": round(float(tau), 5),
                "c_m_q95": round(q95, 5),
            }

        token_score = model._fuse_bp_layers(z_list, st["spike_tau"])
        s_native = F.interpolate(
            token_score.reshape(1, 1, *grid), size=(H, W), mode="bilinear", align_corners=False
        )[0, 0]
        maps_full.append(s_native)
        pixel_S[str(resolution)] = float(s_native[px_y, px_x].item())

        s_small = F.interpolate(
            token_score.reshape(1, 1, *grid), size=(out_h, out_w), mode="bilinear", align_corners=False
        )[0, 0].detach().cpu().numpy().astype(np.float32)
        npz_dict[f"S_r{resolution}"] = s_small

    # Combine maps and apply exact component fill
    a_raw_full = model._combine_maps(maps_full, model.resolutions).detach().cpu().numpy().astype(np.float32)
    a_final_full = pred_map_official.astype(np.float32)
    diff_max = float(np.max(np.abs(model._postprocess_prediction(a_raw_full, rgb_full) - a_final_full)))
    print(f"      Verified official match max_abs_diff={diff_max:.2e}")

    a_raw_small = F.interpolate(
        torch.from_numpy(a_raw_full)[None, None], size=(out_h, out_w), mode="bilinear", align_corners=False
    )[0, 0].numpy().astype(np.float32)
    a_final_small = F.interpolate(
        torch.from_numpy(a_final_full)[None, None], size=(out_h, out_w), mode="bilinear", align_corners=False
    )[0, 0].numpy().astype(np.float32)
    npz_dict["A_raw"] = a_raw_small
    npz_dict["A_final"] = a_final_small

    np.savez_compressed(out_dir / "walnuts_s02_006_shift_2_cache.npz", **npz_dict)

    w_rank = np.array([1 / 16, 7 / 48, 13 / 48, 25 / 48])
    s_vals = np.array([pixel_S[str(r)] for r in model.resolutions])
    renyi_px = float(w_rank @ np.sort(s_vals))
    mean_px = float(np.mean(s_vals))

    active_counts = [len(vs) - 1 for vs in active_views] if active_views is not None else []
    meta = {
        "dataset": "MVTec AD 2",
        "class": "walnuts",
        "shots": len(supports),
        "seed": 0,
        "support_files": [Path(p).name for p in supports],
        "query": str(query_path),
        "native_hw": [H, W],
        "cache_hw": [out_h, out_w],
        "marked_pixel_native_xy": [px_x, px_y],
        "marked_pixel_cache_xy": [px_x * out_w / W, px_y * out_h / H],
        "pixel_S": pixel_S,
        "pixel_z": pixel_z,
        "pixel_renyi_pre_fill": renyi_px,
        "pixel_mean_pre_fill": mean_px,
        "pixel_A_raw": float(a_raw_full[px_y, px_x]),
        "pixel_A_final": float(a_final_full[px_y, px_x]),
        "image_score": float(img_score_official),
        "rot_gate_open": bool(model._bp_rot_gate_open),
        "min_support_rot_ratio": float(model._bp_min_sup_ratio),
        "active_rot_views_per_source": active_counts,
        "stats": stats_meta,
        "lso_histograms": dist_hist,
    }
    (out_dir / "walnuts_s02_006_shift_2_stats.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[3/3] Done in {time.time() - t0:.1f}s!", flush=True)
    print("      pixel_S:", {k: round(v, 3) for k, v in pixel_S.items()})
    print(f"      renyi={renyi_px:.3f}, mean={mean_px:.3f}, A_final(px)={a_final_full[px_y, px_x]:.3f}, "
          f"img_score={img_score_official:.3f}")
    print("      active_rot_views_per_source:", active_counts)


if __name__ == "__main__":
    main()
