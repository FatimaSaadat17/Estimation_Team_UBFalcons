"""Publish the map and run the Planning stand-in. Stops when the stand-in has finished."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    common = {'repo': LaunchConfiguration('repo'), 'run': LaunchConfiguration('run')}
    stand_in = Node(package='cone_map_ros', executable='planning_stand_in', output='screen',
                    parameters=[common])
    return LaunchDescription([
        DeclareLaunchArgument('repo', description='Path to the team repository'),
        DeclareLaunchArgument('run', default_value='base', description='Folder in task2/results'),
        Node(package='cone_map_ros', executable='publisher', output='screen',
             parameters=[common, {'wait_for_subscriber': True}]),
        stand_in,
        RegisterEventHandler(OnProcessExit(target_action=stand_in,
                                           on_exit=[EmitEvent(event=Shutdown())])),
    ])
