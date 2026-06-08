import argparse
from pathlib import Path

import torch


def export_model_only(in_path, out_path, prefix='model.'):
    ckpt = torch.load(in_path, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    model_sd = {
        k[len(prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(prefix)
    }
    if not model_sd:
        raise RuntimeError(f'No keys with prefix {prefix!r} in {in_path}')
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {'state_dict': model_sd}
    if 'meta' in ckpt:
        out['meta'] = ckpt['meta']
    torch.save(out, out_path)
    print(f'wrote {out_path} ({len(model_sd)} tensors)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_ckpt')
    parser.add_argument('output_ckpt')
    parser.add_argument('--prefix', default='model.')
    args = parser.parse_args()
    export_model_only(args.input_ckpt, args.output_ckpt, args.prefix)


if __name__ == '__main__':
    main()
