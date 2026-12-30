from ament_index_python.packages import get_package_share_path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    control_share = get_package_share_path('training_control')

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(control_share / 'launch' / 'control.launch.py')
        ),
        launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'sensors': 'true',
            'dataset': 'false',
            'spawn': LaunchConfiguration('spawn'),
            'target_class': LaunchConfiguration('target_class'),
        }.items(),
    )

    detector = Node(
        package='training_vision',
        executable='detect_cargo',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'device': ParameterValue(LaunchConfiguration('device'), value_type=str),
        }],
    )

    locator = Node(
        package='training_vision',
        executable='locate_cargo',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'target_class': LaunchConfiguration('target_class'),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('spawn', default_value='pickup'),
        DeclareLaunchArgument(
            'target_class', default_value='tool',
            choices=['food', 'tool', 'instrument', 'medicine'],
        ),
        DeclareLaunchArgument(
            'device', default_value='auto', choices=['auto', 'cpu', '0'],
            description='auto uses CUDA 0 when available, otherwise CPU',
        ),
        simulation,
        detector,
        locator,
    ])
