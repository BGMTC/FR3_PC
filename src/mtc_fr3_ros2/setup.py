from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'mtc_fr3_ros2'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Include all launch files.
        (os.path.join('share', package_name, 'launch'), glob('launch/*')),
        # Include all config files.
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools', 'transitions'],
    zip_safe=True,
    maintainer='ros',
    maintainer_email='ben.gifford@the-mtc.org',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'task_executor_fr3 = mtc_fr3_ros2.task_executor_fr3:main',
            'moveit_py_pc_node = mtc_fr3_ros2.moveit_py_pc_node:main',
            'moveit_py_haroon = mtc_fr3_ros2.moveit_py_haroon:main',
            'save_current_pose = mtc_fr3_ros2.save_current_pose:main',
        ],
    },
)
