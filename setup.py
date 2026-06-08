from pathlib import Path

from setuptools import find_packages, setup


def get_version():
    version_file = Path(__file__).parent / 'mmseg' / 'version.py'
    scope = {}
    exec(version_file.read_text(), scope)
    return scope['__version__']


setup(
    name='bridgekd-uda',
    version=get_version(),
    description='BridgeKD UDA semantic segmentation codebase',
    packages=find_packages(exclude=('configs', 'data', 'pretrained', 'work_dirs')),
    include_package_data=True,
)
