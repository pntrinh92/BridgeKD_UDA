import argparse
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from mmseg.models.backbones import mit_b0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--weights',
        default='pretrained/mit_b0.pth',
        help='Converted MiT-B0 backbone weights')
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=1024)
    args = parser.parse_args()

    model = mit_b0(pretrained=args.weights)
    model.eval()
    x = torch.randn(1, 3, args.height, args.width)
    with torch.no_grad():
        feats = model(x)
    print('Loaded:', args.weights)
    print('Input:', tuple(x.shape))
    for i, f in enumerate(feats):
        print(f'  stage{i + 1}: {tuple(f.shape)}')


if __name__ == '__main__':
    main()
