import argparse
import json
import logging
import random
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.geometry import closed_form_inverse_se3
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.rotation import mat_to_quat


logging.getLogger("dinov2").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", message="xFormers is available")
warnings.filterwarnings("ignore", message="dinov2")

torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "/root/autodl-tmp/weights/weight.pt"

def build_pair_index(num_frames, batch_size=1):
    i1_, i2_ = torch.combinations(
        torch.arange(num_frames), 2, with_replacement=False
    ).unbind(-1)
    i1, i2 = [
        (idx[None] + torch.arange(batch_size)[:, None] * num_frames).reshape(-1)
        for idx in [i1_, i2_]
    ]
    return i1, i2


def rotation_angle(rot_gt, rot_pred, batch_size=None, eps=1e-15):
    q_pred = mat_to_quat(rot_pred)
    q_gt = mat_to_quat(rot_gt)

    loss_q = (1 - (q_pred * q_gt).sum(dim=1) ** 2).clamp(min=eps)
    err_q = torch.arccos(1 - 2 * loss_q)
    rel_rangle_deg = err_q * 180 / np.pi

    if batch_size is not None:
        rel_rangle_deg = rel_rangle_deg.reshape(batch_size, -1)

    return rel_rangle_deg


def compare_translation_by_angle(t_gt, t, eps=1e-15, default_err=1e6):
    t_norm = torch.norm(t, dim=1, keepdim=True)
    t = t / (t_norm + eps)

    t_gt_norm = torch.norm(t_gt, dim=1, keepdim=True)
    t_gt = t_gt / (t_gt_norm + eps)

    loss_t = torch.clamp_min(1.0 - torch.sum(t * t_gt, dim=1) ** 2, eps)
    err_t = torch.acos(torch.sqrt(1 - loss_t))
    err_t[torch.isnan(err_t) | torch.isinf(err_t)] = default_err
    return err_t


def translation_angle(tvec_gt, tvec_pred, batch_size=None, ambiguity=True):
    rel_tangle_deg = compare_translation_by_angle(tvec_gt, tvec_pred)
    rel_tangle_deg = rel_tangle_deg * 180.0 / np.pi

    if ambiguity:
        rel_tangle_deg = torch.min(rel_tangle_deg, (180 - rel_tangle_deg).abs())

    if batch_size is not None:
        rel_tangle_deg = rel_tangle_deg.reshape(batch_size, -1)

    return rel_tangle_deg


def calculate_auc_np(r_error, t_error, max_threshold=30):
    error_matrix = np.concatenate((r_error[:, None], t_error[:, None]), axis=1)
    max_errors = np.max(error_matrix, axis=1)
    bins = np.arange(max_threshold + 1)
    histogram, _ = np.histogram(max_errors, bins=bins)
    num_pairs = float(len(max_errors))
    normalized_histogram = histogram.astype(float) / num_pairs
    return np.mean(np.cumsum(normalized_histogram)), normalized_histogram


def se3_to_relative_pose_error(pred_se3, gt_se3, num_frames):
    pair_idx_i1, pair_idx_i2 = build_pair_index(num_frames)

    relative_pose_gt = gt_se3[pair_idx_i1].bmm(
        closed_form_inverse_se3(gt_se3[pair_idx_i2])
    )
    relative_pose_pred = pred_se3[pair_idx_i1].bmm(
        closed_form_inverse_se3(pred_se3[pair_idx_i2])
    )

    rel_rangle_deg = rotation_angle(
        relative_pose_gt[:, :3, :3], relative_pose_pred[:, :3, :3]
    )
    rel_tangle_deg = translation_angle(
        relative_pose_gt[:, :3, 3], relative_pose_pred[:, :3, 3]
    )
    return rel_rangle_deg, rel_tangle_deg


def setup_args():
    parser = argparse.ArgumentParser(
        description="Evaluate VGGT camera poses on the vrs00_per3 sequence"
    )
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--gt_json", type=str, required=True)
    parser.add_argument(
        "--sample_mode",
        type=str,
        choices=["all", "uniform", "random"],
        default="all",
        help="How to choose frames from the full sequence.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=None,
        help="Number of frames to evaluate when sample_mode is uniform/random.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--json_pose_type",
        type=str,
        choices=["w2c", "c2w"],
        default="w2c",
        help="Interpretation of transform_matrix stored in the JSON.",
    )
    parser.add_argument(
        "--save_metrics_path",
        type=str,
        default=None,
        help="Optional path to save metrics and per-pair errors as JSON.",
    )
    return parser.parse_args()


def load_model(device, model_path):
    print("Initializing and loading VGGT model...")
    print(f"USING {model_path}")
    model = VGGT()
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model.to(device)


def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def select_frame_indices(num_total_frames, sample_mode, num_frames, seed):
    if sample_mode == "all" or num_frames is None or num_frames >= num_total_frames:
        return np.arange(num_total_frames, dtype=np.int64)

    if num_frames <= 1:
        raise ValueError("num_frames must be >= 2 for relative pose evaluation.")

    if sample_mode == "uniform":
        return np.linspace(0, num_total_frames - 1, num_frames, dtype=np.int64)

    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(num_total_frames, size=num_frames, replace=False))


def _build_image_name_map(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    valid_suffixes = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    image_name_map = {}

    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix not in valid_suffixes:
            continue
        if path.name in image_name_map:
            raise ValueError(f"Duplicate image basename found: {path.name}")
        image_name_map[path.name] = path.resolve()

    if not image_name_map:
        raise ValueError(f"No images found in {image_dir}")

    return image_name_map


def _convert_pose_matrix(transform_matrix, json_pose_type):
    pose = np.asarray(transform_matrix, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform_matrix, got shape {pose.shape}")

    if json_pose_type == "c2w":
        pose = np.linalg.inv(pose)

    return pose


def load_vrs_sequence(gt_json, image_dir, json_pose_type):
    gt_json = Path(gt_json)
    if not gt_json.is_file():
        raise FileNotFoundError(f"GT JSON not found: {gt_json}")

    payload = json.loads(gt_json.read_text())
    frames = payload.get("frames")
    if not frames:
        raise ValueError(f"No frames found in {gt_json}")

    image_name_map = _build_image_name_map(image_dir)

    sequence = []
    missing_images = []

    for idx, frame in enumerate(frames):
        basename = Path(frame["file_path"]).name
        resolved_path = image_name_map.get(basename)
        if resolved_path is None:
            missing_images.append((idx, frame["file_path"]))
            continue

        pose = _convert_pose_matrix(frame["transform_matrix"], json_pose_type)
        sequence.append(
            {
                "frame_idx": idx,
                "image_name": basename,
                "image_path": str(resolved_path),
                "timestamp": frame.get("timestamp"),
                "pose_w2c": pose,
                "width": frame.get("w"),
                "height": frame.get("h"),
                "fx": frame.get("fl_x"),
                "fy": frame.get("fl_y"),
                "cx": frame.get("cx"),
                "cy": frame.get("cy"),
            }
        )

    if missing_images:
        preview = ", ".join(f"[{i}] {p}" for i, p in missing_images[:5])
        raise FileNotFoundError(
            f"{len(missing_images)} frames from JSON could not be matched to images. "
            f"Examples: {preview}"
        )

    if len(sequence) < 2:
        raise ValueError("Need at least 2 matched frames for relative pose evaluation.")

    return sequence


def validate_sequence(sequence):
    for item in sequence:
        width = item["width"]
        height = item["height"]
        if width is None or height is None:
            continue

        from PIL import Image

        with Image.open(item["image_path"]) as image:
            actual_width, actual_height = image.size

        if (actual_width, actual_height) != (width, height):
            raise ValueError(
                f"Image size mismatch for {item['image_name']}: "
                f"JSON=({width}, {height}), actual=({actual_width}, {actual_height})"
            )


def get_device_and_dtype():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        dtype = (
            torch.bfloat16
            if torch.cuda.get_device_capability()[0] >= 8
            else torch.float16
        )
    else:
        dtype = torch.float32
    return device, dtype


def get_autocast_context(device, dtype):
    if device == "cuda":
        return torch.cuda.amp.autocast(dtype=dtype)
    return nullcontext()


def run_sequence_evaluation(model, sequence, sample_indices, device, dtype):
    sampled = [sequence[idx] for idx in sample_indices]
    image_paths = [item["image_path"] for item in sampled]
    image_names = [item["image_name"] for item in sampled]
    gt_extri = np.stack([item["pose_w2c"][:3, :] for item in sampled], axis=0)

    print(f"Evaluating {len(sampled)} frames")
    print(f"First frame: {image_names[0]}")
    print(f"Last frame: {image_names[-1]}")

    images = load_and_preprocess_images(image_paths).to(device)

    with torch.no_grad():
        with get_autocast_context(device, dtype):
            predictions = model(images)

    gt_extrinsic = torch.from_numpy(gt_extri).to(device=device, dtype=torch.float64)

    with torch.no_grad():
        extrinsic, _ = pose_encoding_to_extri_intri(
            predictions["pose_enc"], images.shape[-2:]
        )
        pred_extrinsic = extrinsic[0].to(dtype=torch.float64)

    add_row = torch.tensor([0, 0, 0, 1], device=device, dtype=torch.float64).expand(
        pred_extrinsic.size(0), 1, 4
    )
    pred_se3 = torch.cat((pred_extrinsic, add_row), dim=1)
    gt_se3 = torch.cat((gt_extrinsic, add_row), dim=1)

    rel_rangle_deg, rel_tangle_deg = se3_to_relative_pose_error(
        pred_se3, gt_se3, len(sampled)
    )

    r_error = rel_rangle_deg.cpu().numpy()
    t_error = rel_tangle_deg.cpu().numpy()
    metrics = {
        "num_frames": len(sampled),
        "num_pairs": int(len(r_error)),
        "R_ACC_5": float((rel_rangle_deg < 5).float().mean().item()),
        "T_ACC_5": float((rel_tangle_deg < 5).float().mean().item()),
        "AUC_30": float(calculate_auc_np(r_error, t_error, max_threshold=30)[0]),
        "AUC_15": float(calculate_auc_np(r_error, t_error, max_threshold=15)[0]),
        "AUC_5": float(calculate_auc_np(r_error, t_error, max_threshold=5)[0]),
        "AUC_3": float(calculate_auc_np(r_error, t_error, max_threshold=3)[0]),
        "sampled_frame_indices": [int(idx) for idx in sample_indices.tolist()],
        "sampled_image_names": image_names,
    }

    return metrics, r_error, t_error


def maybe_save_metrics(save_metrics_path, metrics, r_error, t_error):
    if save_metrics_path is None:
        return

    save_path = Path(save_metrics_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metrics)
    payload["r_error_deg"] = r_error.tolist()
    payload["t_error_deg"] = t_error.tolist()
    save_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved metrics to {save_path}")


def main():
    args = setup_args()
    device, dtype = get_device_and_dtype()

    print(f"Using device: {device}")
    print(f"Using dtype: {dtype}")

    set_random_seeds(args.seed)

    sequence = load_vrs_sequence(
        gt_json=args.gt_json,
        image_dir=args.image_dir,
        json_pose_type=args.json_pose_type,
    )
    validate_sequence(sequence)

    sample_indices = select_frame_indices(
        num_total_frames=len(sequence),
        sample_mode=args.sample_mode,
        num_frames=args.num_frames,
        seed=args.seed,
    )

    if len(sample_indices) < 2:
        raise ValueError("Need at least 2 frames after sampling.")

    print(f"Matched {len(sequence)} / {len(sequence)} frames from JSON to images")
    print(f"Sampling mode: {args.sample_mode}")
    print(f"Selected frame count: {len(sample_indices)}")

    model = load_model(device, MODEL_PATH)
    metrics, r_error, t_error = run_sequence_evaluation(
        model=model,
        sequence=sequence,
        sample_indices=sample_indices,
        device=device,
        dtype=dtype,
    )

    print("=" * 80)
    print(f"R_ACC@5: {metrics['R_ACC_5']:.4f}")
    print(f"T_ACC@5: {metrics['T_ACC_5']:.4f}")
    print(f"AUC@30:  {metrics['AUC_30']:.4f}")
    print(f"AUC@15:  {metrics['AUC_15']:.4f}")
    print(f"AUC@5:   {metrics['AUC_5']:.4f}")
    print(f"AUC@3:   {metrics['AUC_3']:.4f}")
    print(f"Num pairs: {metrics['num_pairs']}")
    print("=" * 80)

    maybe_save_metrics(args.save_metrics_path, metrics, r_error, t_error)


if __name__ == "__main__":
    main()
