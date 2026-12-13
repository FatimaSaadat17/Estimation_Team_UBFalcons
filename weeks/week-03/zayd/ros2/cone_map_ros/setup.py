from setuptools import setup

setup(
    name='cone_map_ros',
    version='0.1.0',
    packages=['cone_map_ros'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/cone_map_ros']),
        ('share/cone_map_ros', ['package.xml']),
        ('share/cone_map_ros/launch', ['launch/demo.launch.py']),
    ],
    install_requires=['setuptools'],
    entry_points={'console_scripts': [
        'publisher = cone_map_ros.publisher:main',
        'planning_stand_in = cone_map_ros.planning_stand_in:main',
    ]},
)
