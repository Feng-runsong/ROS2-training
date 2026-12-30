"""Keep the camera and a single detector under the same launch service as Gazebo."""
from pathlib import Path

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    tools = Path(__file__).resolve().parent
    control = get_package_share_path('training_control') / 'launch/control.launch.py'
    simulation = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(control)))
    python = str(Path.home() / '.venvs/ros-yolo/bin/python')
    weights = str(get_package_share_path('training_vision') / 'models/b1_v5n.pt')
    detector = ExecuteProcess(
        cmd=[python, str(tools.parent / 'src/training_vision/scripts/detect_cargo.py'),
             '--ros-args', '-p', 'use_sim_time:=true', '-p',
             ['model:=', LaunchConfiguration('b1_model', default=weights)],
             '-p', ['imgsz:=', LaunchConfiguration('b1_size', default='640')],
             '-p', ['confidence:=', LaunchConfiguration('b1_conf', default='0.35')],
             '-p', ['half:=', LaunchConfiguration('b1_half', default='false')],
             '-r', '__node:=b1_cargo_detector'],
        name='b1_detector', output='screen')
    viewer = ExecuteProcess(
        cmd=[python, str(tools / 'camera_view.py'), '--label', LaunchConfiguration('label')],
        name='b1_camera', output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('b1_model', default_value=weights),
        DeclareLaunchArgument('b1_size', default_value='640'),
        DeclareLaunchArgument('b1_conf', default_value='0.35'),
        DeclareLaunchArgument('b1_half', default_value='false'),
        DeclareLaunchArgument('label', default_value='全部物资'),
        simulation, detector, viewer,
    ])
