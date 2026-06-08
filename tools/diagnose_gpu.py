#!/usr/bin/env python3
import platform
import subprocess
import sys


def main():
    kernel = platform.release()
    print('Kernel:', kernel)
    print()

    print('--- nvidia-smi ---')
    try:
        out = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            check=False,
        )
        print(out.stdout or out.stderr)
        print('exit code:', out.returncode)
    except FileNotFoundError:
        print('nvidia-smi not found in PATH')

    print()
    print('--- installed NVIDIA kernel modules (dpkg) ---')
    subprocess.run(
        ['bash', '-c',
         "dpkg -l 'linux-modules-nvidia*' 2>/dev/null | awk '/^ii/ {print $2}' | tail -5"],
        check=False,
    )

    import os
    mod_path = f'/lib/modules/{kernel}'
    driver_ko = os.path.join(
        mod_path, 'updates', 'dkms', 'nvidia.ko.zst')
    has_driver = os.path.isfile(driver_ko)
    print()
    print('NVIDIA driver module (updates/dkms/nvidia.ko.zst):',
          'yes' if has_driver else 'NO — install linux-modules-nvidia-580-open-' + kernel)

    print()
    print('--- PyTorch CUDA ---')
    try:
        import torch
        print('torch:', torch.__version__)
        print('cuda available:', torch.cuda.is_available())
        print('device count:', torch.cuda.device_count())
    except ImportError:
        print('torch not installed')

    print()
    if not has_driver:
        print('Suggested fix:')
        print(f'  sudo apt update')
        print(f'  sudo apt install -y linux-modules-nvidia-580-open-{kernel}')
        print('  sudo modprobe nvidia')
        print('  nvidia-smi')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
