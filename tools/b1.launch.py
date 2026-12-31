# 【文件职责】正式 B1 的联合启动文件，将 Gazebo 控制仿真、单一 YOLO 检测器、预览放在同一次 launch 生命周期。
# 【调用时机】b1.py 选定工位并启用预览时，由 ros2 launch 读取。
# 【输入与输出】传入模型路径、检测尺寸、阈值、FP16 及标签；启动仿真、检测和预览；定位留给 return_pickup 后期启动。
"""Keep the camera and a single detector under the same launch service as Gazebo."""
from pathlib import Path

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


# 声明视觉参数，启动专用 Python 环境下的 detector/viewer 及 control.launch.py。
def generate_launch_description():
    tools = Path(__file__).resolve().parent
    control = get_package_share_path('training_control') / 'launch/control.launch.py'
    simulation = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(control)))
    python = str(Path.home() / '.venvs/ros-yolo/bin/python')
    weights = str(get_package_share_path('training_vision') / 'models/b1_v5n.pt')
    # 专用节点名 b1_cargo_detector；后续 FineAlign 检查身份并复用发布者。
    detector = ExecuteProcess(
        cmd=[python, str(tools.parent / 'src/training_vision/scripts/detect_cargo.py'),
             '--ros-args', '-p', 'use_sim_time:=true', '-p',
             ['model:=', LaunchConfiguration('b1_model', default=weights)],
             '-p', ['imgsz:=', LaunchConfiguration('b1_size', default='640')],
             '-p', ['confidence:=', LaunchConfiguration('b1_conf', default='0.35')],
             '-p', ['half:=', LaunchConfiguration('b1_half', default='false')],
             '-r', '__node:=b1_cargo_detector'],
        name='b1_detector', output='screen')
    # 相机预览与检测分进程，预览不会向底盘发指令。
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
