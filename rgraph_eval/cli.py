import argparse
import json
from pathlib import Path

from .matching import PrefixMatcher
from .score import score_pair


def main():
    parser = argparse.ArgumentParser(
        description="Score extracted reference and predicted robot videos."
    )
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("prediction", type=Path, nargs="?")
    parser.add_argument(
        "--mapping",
        type=Path,
        help="JSON object mapping predicted IDs to reference IDs",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        help="JSON array of pairs, paths relative to this manifest",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-iou", type=float, default=0.30)
    parser.add_argument("--min-cosine", type=float, default=0.80)
    args = parser.parse_args()
    matcher = PrefixMatcher(args.min_iou, args.min_cosine, args.device)

    def evaluate(ref, pred, mapping):
        return score_pair(
            ref, pred, mapping=mapping, matcher=matcher if mapping is None else None
        )

    if args.batch:
        if args.reference or args.prediction or args.mapping:
            parser.error("--batch takes its paths and mappings from the manifest")
        root = args.batch.parent
        for item in json.loads(args.batch.read_text()):
            result = evaluate(
                root / item["reference"], root / item["prediction"], item.get("mapping")
            )
            print(json.dumps({"id": item["id"], **result}, allow_nan=False), flush=True)
    else:
        if not args.reference or not args.prediction:
            parser.error("Provide reference and prediction directories or --batch")
        mapping = json.loads(args.mapping.read_text()) if args.mapping else None
        print(
            json.dumps(
                evaluate(args.reference, args.prediction, mapping),
                indent=2,
                allow_nan=False,
            )
        )
