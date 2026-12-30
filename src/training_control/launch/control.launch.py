from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    control_share = get_package_share_path('training_control')
    bringup_share = get_package_share_path('training_bringup')

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(bringup_share / 'launch' / 'sim.launch.py')
        ),
        launch_arguments={
            'robot_xacro': str(
                control_share / 'urdf' / 'controlled_robot.urdf.xacro'
            ),
            'gui': LaunchConfiguration('gui'),
            'sensors': LaunchConfiguration('sensors'),
            'spawn': LaunchConfiguration('spawn'),
            'target_class': LaunchConfiguration('target_class'),
            'dataset': LaunchConfiguration('dataset'),
        }.items(),
    )

    controllers = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            '--controller-manager', '/controller_manager',
            '--controller-manager-timeout', '60',
            '--controller', 'joint_state_broadcaster',
            '--controller', 'diff_drive_controller',
            '--param-file',
            str(control_share / 'config' / 'controllers.yaml'),
            '--controller', 'arm_controller',
            '--param-file',
            str(control_share / 'config' / 'controllers.yaml'),
        ],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('sensors', default_value='false'),
        DeclareLaunchArgument('spawn', default_value='start',
                              description='start, pickup, or station 1-4 (near) / 5-8 (far) from left to right.'),
        DeclareLaunchArgument(
            'target_class', default_value='tool',
            choices=['food', 'tool', 'instrument', 'medicine'],
        ),
        DeclareLaunchArgument('dataset', default_value='false'),
        simulation,
        controllers,
    ])
