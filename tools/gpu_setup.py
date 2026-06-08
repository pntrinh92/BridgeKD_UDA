import platform
import socket
import subprocess


def _kernel_release():
    return platform.release()


def _driver_install_hint():
    kernel = _kernel_release()
    return (
        'NVIDIA driver is not loaded (nvidia-smi cannot talk to the driver).\n'
        f'Current kernel: {kernel}\n'
        'Install kernel modules for this kernel, then load the driver:\n'
        f'  sudo apt update\n'
        f'  sudo apt install -y linux-modules-nvidia-580-open-{kernel}\n'
        f'  sudo modprobe nvidia\n'
        'If the package is missing, reboot into a kernel that already has NVIDIA modules '
        '(e.g. 6.17.0-22-generic) or run: sudo apt install linux-modules-nvidia-580-open-generic-hwe-24.04\n'
        'Verify: nvidia-smi'
    )


def find_free_port(start=29600, end=30000):
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(('127.0.0.1', port)) != 0:
                return port
    raise RuntimeError(f'No free TCP port in range {start}-{end}')


def _query_gpu_memory_nvidia_smi():
    out = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index,memory.used,memory.total',
            '--format=csv,noheader,nounits',
        ],
        text=True,
        stderr=subprocess.STDOUT,
    )
    gpus = []
    for line in out.strip().splitlines():
        idx, used, total = [x.strip() for x in line.split(',')]
        gpus.append({
            'id': int(idx),
            'used_mb': int(used),
            'total_mb': int(total),
        })
    return gpus


def _query_gpu_memory_torch():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise RuntimeError('PyTorch sees no CUDA devices')
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        total_mb = props.total_memory // (1024 * 1024)
        if hasattr(torch.cuda, 'mem_get_info'):
            free_b, total_b = torch.cuda.mem_get_info(i)
            used_mb = (total_b - free_b) // (1024 * 1024)
            total_mb = total_b // (1024 * 1024)
        else:
            used_mb = 0
        gpus.append({
            'id': i,
            'used_mb': used_mb,
            'total_mb': total_mb,
        })
    return gpus


def query_gpu_memory_mb():
    smi_error = None
    try:
        return _query_gpu_memory_nvidia_smi()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        smi_error = exc
    try:
        gpus = _query_gpu_memory_torch()
        print(
            'Warning: nvidia-smi unavailable; using PyTorch for GPU memory info.')
        return gpus
    except RuntimeError:
        pass
    raise RuntimeError(_driver_install_hint()) from smi_error


def select_free_gpus(threshold_mb=2500, min_count=1, max_count=4):
    gpus = query_gpu_memory_mb()
    idle = [g['id'] for g in gpus if g['used_mb'] < threshold_mb]
    if len(idle) >= min_count:
        return idle[:max_count]

    if not gpus:
        raise RuntimeError('No GPUs detected')

    by_free = sorted(
        gpus,
        key=lambda g: g['total_mb'] - g['used_mb'],
        reverse=True,
    )
    selected = [g['id'] for g in by_free[:max_count]]
    if len(selected) < min_count:
        detail = ', '.join(
            f"GPU{g['id']}:{g['used_mb']}/{g['total_mb']}MB" for g in gpus)
        raise RuntimeError(
            f'Need at least {min_count} GPU(s), but only {len(gpus)} detected. '
            f'Current: {detail}')

    detail = ', '.join(
        f"GPU{g['id']}:{g['used_mb']}/{g['total_mb']}MB "
        f"({g['total_mb'] - g['used_mb']}MB free)"
        for g in gpus if g['id'] in selected)
    print(
        f'Warning: no GPU with <{threshold_mb}MB used; '
        f'falling back to GPU(s) with most free memory: {detail}')
    return selected


def resolve_training_gpus(requested_ngpus=None, threshold_mb=2500):
    if requested_ngpus is None:
        requested_ngpus = 4
    free = select_free_gpus(
        threshold_mb=threshold_mb,
        min_count=1,
        max_count=requested_ngpus)
    ngpus = min(requested_ngpus, len(free))
    return free[:ngpus], ngpus


def _format_supported_archs(archs):
    return ', '.join(archs) if archs else 'none reported'


def validate_torch_cuda_arch(gpu_ids=None):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch CUDA is not available in this environment.')

    supported_archs = set(torch.cuda.get_arch_list())
    unsupported = []
    if gpu_ids is None:
        gpu_ids = range(torch.cuda.device_count())
    for gpu_id in gpu_ids:
        major, minor = torch.cuda.get_device_capability(gpu_id)
        arch = f'sm_{major}{minor}'
        if arch not in supported_archs:
            unsupported.append((gpu_id, torch.cuda.get_device_name(gpu_id), arch))

    if unsupported:
        devices = '\n'.join(
            f'  GPU{gpu_id}: {name} requires {arch}'
            for gpu_id, name, arch in unsupported)
        raise RuntimeError(
            'The installed PyTorch CUDA build cannot run on the selected GPU(s).\n'
            f'torch: {torch.__version__}, CUDA: {torch.version.cuda}\n'
            f'Supported CUDA archs: {_format_supported_archs(torch.cuda.get_arch_list())}\n'
            f'Unsupported selected GPU(s):\n{devices}\n'
            'For the pinned BridgeKD/DUDA environment, use an Ampere-or-older GPU. '
            'On Blackwell, use a PyTorch CUDA 12.8+ environment such as torch_bw '
            'with the repo compatibility patches, not the legacy duda env.')


def patch_mmcv_parallel_for_torch2():
    import torch

    major = int(torch.__version__.split('.', 1)[0])
    if major < 2:
        return

    try:
        import mmcv.parallel._functions as mmcv_parallel_functions
        from torch.nn.parallel import _functions as torch_parallel_functions
    except ImportError:
        return

    original_get_stream = torch_parallel_functions._get_stream

    def get_stream(device):
        if isinstance(device, int):
            device = torch.device('cuda', device)
        return original_get_stream(device)

    mmcv_parallel_functions._get_stream = get_stream


def scaled_lr(base_lr, n_gpus, samples_per_gpu, ref_gpus=1, ref_samples=2):
    global_batch = n_gpus * samples_per_gpu
    ref_batch = ref_gpus * ref_samples
    return base_lr * global_batch / ref_batch
