# 【文件职责】在仿真底座上接入 ros2_control，加载四轮差速和四关节轨迹控制器。
# 【调用时机】A2/A3/A4 的演示、B1 启动以及手动 ros2 launch training_control control.launch.py 时调用。
# 【输入与输出】把 controlled_robot.urdf.xacro 传给 sim.launch.py，再由 controller_manager spawner 加载三个控制器。
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


# 组合底座仿真和控制器 spawner；返回 LaunchDescription，不直接发布速度。
def generate_launch_description():
    control_share = get_package_share_path('training_control')
    bringup_share = get_package_share_path('training_bringup')

    # 替换原始被动机器人模型为带 ros2_control 接口的模型，其余场地启动参数向下传递。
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

    # spawner 等待 controller_manager 服务，激活关节状态广播、底盘和机械臂控制器。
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
