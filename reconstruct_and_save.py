import os
import glob
import argparse
import numpy as np
import torch

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


# 固定权重路径
CKPT_PATH = "/root/autodl-tmp/weight/model.pt"


def list_images(image_folder: str):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"]
    image_names = []
    for ext in exts:
        image_names.extend(glob.glob(os.path.join(image_folder, ext)))
    return sorted(image_names)


def reorder_images(image_names, refer=None):
    if len(image_names) <= 1:
        return image_names

    if refer is None:
        refer_idx = 0
    else:
        refer_idx = refer - 1
        if refer_idx < 0 or refer_idx >= len(image_names):
            raise ValueError(f"--refer 超出范围: {refer}, 当前共有 {len(image_names)} 张图")

    refer_image = image_names[refer_idx]
    remaining_images = image_names[:refer_idx] + image_names[refer_idx + 1 :]

    return [refer_image] + remaining_images


def select_image_range(image_names, begin=None, end=None):
    if begin is None and end is None:
        return image_names

    if begin is None or end is None:
        raise ValueError("--begin 和 --end 需要同时指定")
    if begin < 1:
        raise ValueError("--begin 必须 >= 1")
    if end < begin:
        raise ValueError("--end 必须 >= --begin")
    if end > len(image_names):
        raise ValueError(f"--end 超出范围: {end}, 当前共有 {len(image_names)} 张图")

    selected = image_names[begin - 1 : end]
    print(f"选择从第 {begin} 到第 {end} 帧, 共 {end - begin + 1} 张")
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_folder", type=str, required=True, help="图片文件夹")
    parser.add_argument("--out_path", type=str, required=True, help="保存结果的 npz 路径")
    parser.add_argument("--max_images", type=int, default=None, help="只取前 N 张图，默认全部")
    parser.add_argument("--begin", type=int, default=None, help="指定从第几帧开始选取，从 1 开始")
    parser.add_argument("--end", type=int, default=None, help="指定到第几帧结束选取，从 1 开始")
    parser.add_argument("--refer", type=int, default=None, help="参考帧编号，从 1 开始；默认使用排序后的第一帧")
    args = parser.parse_args()

    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"找不到权重文件: {CKPT_PATH}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    image_names = list_images(args.image_folder)
    if args.max_images is not None:
        image_names = image_names[:args.max_images]
    image_names = select_image_range(image_names, begin=args.begin, end=args.end)

    if len(image_names) == 0:
        raise ValueError(f"在 {args.image_folder} 下没有找到图片")

    image_names = reorder_images(image_names, refer=args.refer)

    print(f"Using device: {device}")
    print(f"Found {len(image_names)} images")
    refer_frame_num = args.refer if args.refer is not None else 1
    print(f"Reference frame number: {refer_frame_num}")
    print(f"Reference frame file: {os.path.basename(image_names[0])}")
    print(f"Loading model from local checkpoint: {CKPT_PATH}")

    model = VGGT()
    state_dict = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print("Loading and preprocessing images...")
    images = load_and_preprocess_images(image_names).to(device)
    print(f"Images shape: {images.shape}")

    print("Running inference...")
    with torch.no_grad():
        if device == "cuda":
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images)
        else:
            predictions = model(images)

    print("Converting pose encoding to camera matrices...")
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    print("Saving results...")
    save_dict = {
        "image_names": np.array(image_names),
        "refer_frame_num": np.array(refer_frame_num, dtype=np.int32),
    }

    for k, v in predictions.items():
        if isinstance(v, torch.Tensor):
            save_dict[k] = v.detach().cpu().numpy().squeeze(0)

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    np.savez(args.out_path, **save_dict)

    print(f"Saved to: {args.out_path}")


if __name__ == "__main__":
    main()
