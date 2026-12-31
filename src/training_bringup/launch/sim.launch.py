# 【文件职责】仿真最底层启动文件，负责生成场地、解析机器人 Xacro、启动 Gazebo 与 ROS 桥接。
# 【调用时机】执行 ros2 launch training_bringup sim.launch.py，或 control.launch.py 包含它时，由 ROS Launch 调用。
# 【输入与输出】入参 gui、sensors、spawn、seed、dataset 等；输出运行中的场地、机器人模型、仿真时钟和传感器 ROS 话题。
"""Run the indoor training world with a selectable robot description."""

import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_prefix, get_package_share_path
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetLaunchConfiguration,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro

from training_sim.field import cargo_orders, prepare_field


STATIONS = [str(i) for i in range(1, 9)]


# Launch 解析参数后执行：实际生成文件、选择车位，并返回一组启动动作。
def launch_simulation(context):
    gui = LaunchConfiguration('gui').perform(context) == 'true'
    sensors = LaunchConfiguration('sensors').perform(context) == 'true'
    dataset = LaunchConfiguration('dataset').perform(context) == 'true'
    if dataset and not sensors:
        raise ValueError('dataset requires sensors:=true')
    robot_path = LaunchConfiguration('robot_xacro').perform(context)
    description = xacro.process_file(
        robot_path, mappings={'sensors': str(sensors).lower(), 'dataset': str(dataset).lower()}
    ).toxml()

    # 先根据场地配置生成 SDF 世界和栅格地图；不使用预先录好的路径。
    sim_share = get_package_share_path('training_sim')
    output_arg = LaunchConfiguration('run_directory').perform(context)
    output = Path(output_arg or tempfile.mkdtemp(prefix='training-field-')).expanduser().resolve()
    seed = int(LaunchConfiguration('seed').perform(context))
    gap = float(LaunchConfiguration('bar_gap').perform(context))
    world, field = prepare_field(
        sim_share / 'config' / 'field.yaml', sim_share / 'assets' / 'labels', output, seed, gap, dataset
    )
    location = LaunchConfiguration('spawn').perform(context)
    actions = [LogInfo(msg=f'Field files and navigation maps: {output}')]
    # 起点可以是入口、指定类别或 1~8 工位；车放在箱前约 0.445 m。
    if location == 'start':
        spawn_x, spawn_y = field['start_center']
    else:
        if location == 'pickup':
            row = 0
            target = LaunchConfiguration('target_class').perform(context)
            column = field['near_order'].index(target)
        elif location in STATIONS:
            row, column = divmod(int(location) - 1, 4)
            target = cargo_orders(field, seed)[row][column]
            # The optional vision launch starts its locator after this include.
            actions.append(SetLaunchConfiguration('target_class', target))
        else:
            raise ValueError('spawn 必须是 start、pickup 或 1 到 8 的工位编号')
        spawn_x = field['storage_rows'][row] - 0.445
        spawn_y = field['storage_columns'][column]
        index = row * 4 + column
        actions.append(LogInfo(msg=(
            f'工位 {index + 1} 号，cargo_{index}，{target}，'
            f'车心 x={spawn_x:.3f} m，y={spawn_y:.3f} m，朝向 +X'
        )))
    plugin_dir = str(Path(get_package_prefix('training_sim')) / 'lib')
    plugin_paths = [plugin_dir, os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', '')]
    server_command = ['gz', 'sim', '-s', '-r']
    if sensors and not gui:
        server_command.append('--headless-rendering')
    server_command.append(str(world))
    server = ExecuteProcess(
        cmd=server_command,
        # Give the server time to unload ROS plugins before launch escalates SIGINT.
        sigterm_timeout='12.0',
        additional_env={
            'GZ_SIM_SYSTEM_PLUGIN_PATH': os.pathsep.join(filter(None, plugin_paths))
        },
        output='screen',
    )

    # Gazebo 时钟桥接为 ROS /clock；仅 sensors 为 true 时桥接相机和雷达。
    clock = '/world/training_room/clock'
    bridge_topics = [f'{clock}@rosgraph_msgs/msg/Clock[gz.msgs.Clock']
    if sensors:
        bridge_topics.extend((
            '/training/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/training/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/training/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/training/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
        ))

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'training_room', '-name', 'training_robot',
            '-topic', '/robot_description', '-x', str(spawn_x), '-y', str(spawn_y), '-z', '0.004',
        ],
        output='screen',
    )

    # Launch 的进程退出回调；机器人生成失败则关闭整套仿真。
    def check_spawn(event, _context):
        if event.returncode != 0:
            return [Shutdown(reason='Failed to spawn training_robot')]
        return []

    # 启动服务端、robot_state_publisher（TF）、桥接节点及机器人生成进程；任一关键进程异常退出会结束仿真。
    actions.extend([
        RegisterEventHandler(OnProcessExit(
            target_action=server, on_exit=[Shutdown(reason='Gazebo server exited')]
        )),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=check_spawn)),
        server,
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=bridge_topics,
            remappings=[(clock, '/clock')],
            output='screen',
        ),
        spawn,
    ])
    if gui:
        client = ExecuteProcess(cmd=['gz', 'sim', '-g'], output='screen')
        actions.extend([
            RegisterEventHandler(OnProcessExit(
                target_action=client, on_exit=[Shutdown(reason='Gazebo GUI exited')]
            )),
            client,
        ])
    return actions


# ROS Launch 约定入口；声明外部参数，最后用 OpaqueFunction 在运行期取得参数值。
def generate_launch_description():
    model = get_package_share_path('training_description') / 'urdf' / 'training_robot.urdf.xacro'
    return LaunchDescription([
        DeclareLaunchArgument(
            'gui', default_value='true', choices=['true', 'false'],
            description='Run the Gazebo GUI.',
        ),
        DeclareLaunchArgument(
            'sensors', default_value='false', choices=['true', 'false'],
            description='Enable the camera and LiDAR and publish their ROS topics.',
        ),
        DeclareLaunchArgument(
            'robot_xacro', default_value=str(model),
            description='Path to the robot Xacro to spawn.',
        ),
        DeclareLaunchArgument(
            'spawn', default_value='start', choices=['start', 'pickup', *STATIONS],
            description='Entrance, class-based pickup, or station 1-4 (near) / 5-8 (far) from left to right.',
        ),
        DeclareLaunchArgument(
            'target_class', default_value='tool',
            choices=['food', 'tool', 'instrument', 'medicine'],
            description='Select a front-row starting station only when spawn:=pickup.',
        ),
        DeclareLaunchArgument(
            'seed', default_value='7',
            description='Random seed for the order of the blocks in the far row.',
        ),
        DeclareLaunchArgument(
            'bar_gap', default_value='1.0',
            description='Width of the passage between the low barriers in meters (0.85–1.05).',
        ),
        DeclareLaunchArgument(
            'run_directory', default_value='',
            description='Directory for the generated SDF and navigation maps.',
        ),
        DeclareLaunchArgument('dataset', default_value='false'),
        OpaqueFunction(function=launch_simulation),
    ])
