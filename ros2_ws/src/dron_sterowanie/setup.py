import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'dron_sterowanie'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='RTkachen',
    maintainer_email='rtkachenko@tuta.io',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'regulator = dron_sterowanie.regulator:main',
            'trajectory_generator = dron_sterowanie.trajectory_generator:main',
            'kpi_evaluator = dron_sterowanie.kpi_evaluator:main',
        ],
    },
)
