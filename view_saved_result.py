import argparse
import numpy as np
from demo_viser import viser_wrapper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz_path", type=str, required=True, help="保存好的 npz 文件")
    parser.add_argument("--port", type=int, default=6008, help="viser 端口")
    parser.add_argument("--conf_threshold", type=float, default=85.0)
    parser.add_argument("--use_point_map", action="store_true")
    args = parser.parse_args()

    data = np.load(args.npz_path, allow_pickle=False)
    predictions = {k: data[k] for k in data.files if k != "image_names"}

    print(f"Loaded: {args.npz_path}")
    print("Starting viewer...")

    viser_wrapper(
        predictions,
        port=args.port,
        init_conf_threshold=args.conf_threshold,
        use_point_map=args.use_point_map,
        background_mode=False,
        mask_sky=False,
        image_folder=None,
    )


if __name__ == "__main__":
    main()