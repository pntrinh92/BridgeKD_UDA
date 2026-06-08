import argparse
import re
from collections import OrderedDict

import torch


def hf_to_mmseg(hf_state_dict):
    out = OrderedDict()
    for key, value in hf_state_dict.items():
        if not key.startswith('segformer.encoder.'):
            continue
        rest = key[len('segformer.encoder.'):]

        if rest.startswith('patch_embeddings.'):
            stage = int(rest.split('.')[1])
            suffix = '.'.join(rest.split('.')[2:])
            if suffix.startswith('layer_norm.'):
                suffix = suffix.replace('layer_norm.', 'norm.')
            mm_key = f'patch_embed{stage + 1}.{suffix}'
            out[mm_key] = value
            continue

        if rest.startswith('layer_norm.'):
            stage = int(rest.split('.')[1])
            suffix = '.'.join(rest.split('.')[2:])
            out[f'norm{stage + 1}.{suffix}'] = value
            continue

        m = re.match(
            r'block\.(\d+)\.(\d+)\.attention\.self\.(query|key|value)\.(weight|bias)',
            rest)
        if m:
            stage, block, part, suffix = m.groups()
            stage_i = int(stage) + 1
            block_i = int(block)
            if part == 'query':
                out[f'block{stage_i}.{block_i}.attn.q.{suffix}'] = value
            elif part == 'key':
                k_key = f'block{stage_i}.{block_i}.attn.kv.{suffix}'
                v_key_hf = (
                    f'segformer.encoder.block.{stage}.{block}.attention.self.'
                    f'value.{suffix}')
                out[k_key] = torch.cat([value, hf_state_dict[v_key_hf]], dim=0)
            continue

        m = re.match(
            r'block\.(\d+)\.(\d+)\.attention\.self\.(sr|layer_norm)\.(weight|bias)',
            rest)
        if m:
            stage, block, part, suffix = m.groups()
            stage_i = int(stage) + 1
            block_i = int(block)
            if part == 'sr':
                out[f'block{stage_i}.{block_i}.attn.sr.{suffix}'] = value
            else:
                out[f'block{stage_i}.{block_i}.attn.norm.{suffix}'] = value
            continue

        m = re.match(
            r'block\.(\d+)\.(\d+)\.attention\.output\.dense\.(weight|bias)', rest)
        if m:
            stage, block, suffix = m.groups()
            stage_i = int(stage) + 1
            block_i = int(block)
            out[f'block{stage_i}.{block_i}.attn.proj.{suffix}'] = value
            continue

        m = re.match(r'block\.(\d+)\.(\d+)\.layer_norm_(\d+)\.(weight|bias)', rest)
        if m:
            stage, block, ln, suffix = m.groups()
            stage_i = int(stage) + 1
            block_i = int(block)
            out[f'block{stage_i}.{block_i}.norm{ln}.{suffix}'] = value
            continue

        m = re.match(r'block\.(\d+)\.(\d+)\.mlp\.(dense1|dense2|dwconv\.dwconv)\.(weight|bias)', rest)
        if m:
            stage, block, part, suffix = m.groups()
            stage_i = int(stage) + 1
            block_i = int(block)
            if part == 'dense1':
                mm_part = 'fc1'
            elif part == 'dense2':
                mm_part = 'fc2'
            else:
                mm_part = 'dwconv.dwconv'
            out[f'block{stage_i}.{block_i}.mlp.{mm_part}.{suffix}'] = value
            continue

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--src',
        default='pretrained/hf_mit-b0/pytorch_model.bin',
        help='Hugging Face pytorch_model.bin path')
    parser.add_argument(
        '--dst',
        default='pretrained/mit_b0.pth',
        help='Output checkpoint for DUDA/MMSeg MiT-B0 backbone')
    args = parser.parse_args()

    hf_sd = torch.load(args.src, map_location='cpu')
    mm_sd = hf_to_mmseg(hf_sd)
    torch.save(mm_sd, args.dst)
    print(f'Converted {len(mm_sd)} tensors -> {args.dst}')


if __name__ == '__main__':
    main()
