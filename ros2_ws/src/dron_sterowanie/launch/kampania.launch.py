import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    params_file = os.path.join(
        get_package_share_directory('dron_sterowanie'),
        'config',
        'regulator_params.yaml'
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Wspólny zegar symulacji Gazebo (/clock) dla wszystkich węzłów'
        ),

        Node(
            package='dron_sterowanie',
            executable='regulator_node',
            name='regulator_node',
            output='screen',
            parameters=[params_file, {'use_sim_time': use_sim_time}],
        ),

        Node(
            package='dron_sterowanie',
            executable='kpi_evaluator',
            name='kpi_evaluator_node',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),

        Node(
            package='dron_sterowanie',
            executable='trajectory_generator',
            name='trajectory_generator_node',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time, 'auto_start': False}],
        ),

        Node(
            package='dron_ai',
            executable='most_ai',
            name='most_ai_node',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
    ])
