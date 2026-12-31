# 【文件职责】简单的视觉联调启动入口，组合控制仿真、YOLO 检测和 RGB-D 三维定位。
# 【调用时机】执行 ros2 launch training_vision vision.launch.py 时使用；正式 B1 工位演示则通过 tools/b1.launch.py 和 return_pickup.py 分阶段组织。
# 【输入与输出】强制开启传感器；启动 detect_cargo 和 locate_cargo，指定类别及 CPU/GPU；不自动启动抓取或底盘对准。
from ament_index_python.packages import get_package_share_path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# 声明视觉启动参数，建立三个 Launch 动作；ROS Launch 调用。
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

    # 检测节点识别所有物资，发布二维框。
    detector = Node(
        package='training_vision',
        executable='detect_cargo',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'device': ParameterValue(LaunchConfiguration('device'), value_type=str),
        }],
    )

    # 定位节点只选目标类别，依据深度和 TF 输出底盘坐标系中的点。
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
