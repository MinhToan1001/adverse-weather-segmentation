"""Generate GPU notebooks and upload bundles from a single Project-CV checkout."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track', choices=('all', 'research', 'b2-style', 'foundation', 'semshade'), default='all')
    parser.add_argument('--include-deeplab', action='store_true', help='Add optional DeepLab study controls')
    parser.add_argument('--training-code', type=Path, help='Original research code-only ZIP for exact resume')
    parser.add_argument('--style-mode', choices=('train_eval', 'evaluate', 'report'),
                        help='Set the default action in all B2 Style notebooks')
    args = parser.parse_args()
    if args.track in ('all', 'research'):
        from scripts.build_dg_research_notebooks import MODELS, PRIMARY_MODELS, build_gpu
        build_gpu(tuple(MODELS) if args.include_deeplab else PRIMARY_MODELS, args.training_code)
    if args.track in ('all', 'b2-style'):
        from scripts.build_kaggle_notebooks import build
        build(style_mode=args.style_mode)
    if args.track in ('all', 'foundation'):
        from scripts.build_foundation_notebooks import build
        build()
    if args.track in ('all', 'semshade'):
        from scripts.build_v3_notebooks import build as build_v3, clean_stale_notebooks
        from scripts.v3_notebook_paths import V3_NOTEBOOKS
        clean_stale_notebooks()
        for arm in V3_NOTEBOOKS:
            build_v3(arm)


if __name__ == '__main__':
    main()
