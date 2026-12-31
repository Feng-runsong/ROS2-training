# 【文件职责】测试 1~8 工位、模型启动参数、选择类别传递以及非法输入拒绝。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Verify B1 station selection without launching Gazebo or a ROS graph."""
from io import StringIO
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_share_path
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription, SetLaunchConfiguration
from launch.utilities import perform_substitutions
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import b1
import realign_tool
import return_pickup


def launch_file(package, file):
    return runpy.run_path(str(ROOT / 'src' / package / 'launch' / f'{file}.launch.py'))


class StationTests(unittest.TestCase):
    def test_numbered_stations_match_generated_world_and_menu(self):
        sim = launch_file('training_bringup', 'sim')['launch_simulation']
        robot = get_package_share_path('training_control') / 'urdf/controlled_robot.urdf.xacro'
        ctx = LaunchContext()
        with TemporaryDirectory() as out, patch('training_sim.field.write_map'):
            ctx.launch_configurations.update(gui='false', sensors='true', dataset='false',
                                             robot_xacro=str(robot), bar_gap='1.0', run_directory=out)
            for seed in (7, 20):
                for number in range(1, 9):
                    with self.subTest(seed=seed, number=number):
                        ctx.launch_configurations.update(spawn=str(number), seed=str(seed),
                                                         target_class='tool')
                        actions = sim(ctx)
                        for action in actions:
                            if isinstance(action, SetLaunchConfiguration):
                                action.execute(ctx)
                        cmd = [perform_substitutions(ctx, arg) for arg in actions[-1].cmd[1:]]
                        x, y = [float(cmd[cmd.index(flag) + 1]) for flag in ('-x', '-y')]
                        tree = ET.parse(Path(out) / 'training_room.sdf')
                        box = tree.find(f".//model[@name='cargo_{number - 1}']")
                        bx, by = map(float, box.findtext('pose').split()[:2])
                        self.assertAlmostEqual(bx - x, .445)
                        self.assertEqual(y, by)
                        self.assertAlmostEqual(x, .855 if number <= 4 else 1.855)
                        self.assertEqual(y, [1.5, .5, -.5, -1.5][(number - 1) % 4])
                        target = Path(box.findtext('.//albedo_map')).stem
                        self.assertEqual(ctx.launch_configurations['target_class'], target)
                        with patch('b1.os.execvp') as launch, patch('sys.stdout', new=StringIO()) as log:
                            b1.main([str(number), '--seed', str(seed)])
                        self.assertIn(f'--target {target}', log.getvalue())
                        self.assertIn(f'spawn:={number}', launch.call_args.args[1])
                        self.assertIn(f'seed:={seed}', launch.call_args.args[1])
                        self.assertIn('sensors:=true', launch.call_args.args[1])

    def test_menu_reprompts_or_cancels_before_launch(self):
        with patch('b1.os.execvp') as launch, patch('sys.stdout', new=StringIO()) as log:
            with patch('builtins.input', side_effect=['0', '9', '', 'food', 'q']):
                b1.main([])
            launch.assert_not_called()
            with patch('builtins.input', return_value='5'):
                b1.main([])
            launch.assert_called_once()
            self.assertIn('spawn:=5', launch.call_args.args[1])
            self.assertIn('5 号，药品箱，cargo_4', log.getvalue())
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                b1.main(['9'])
            launch.assert_called_once()

    def test_station_and_start_are_independent(self):
        # Build launch actions in memory, never execute them.
        ctx = LaunchContext()
        sim = launch_file('training_bringup', 'sim')['launch_simulation']
        includes = []
        for package, file in (('training_control', 'control'), ('training_vision', 'vision')):
            ld = launch_file(package, file)['generate_launch_description']()
            include = next(e for e in ld.entities if isinstance(e, IncludeLaunchDescription))
            includes.append(dict(include.launch_arguments))
        field = yaml.safe_load((ROOT / 'src/training_sim/config/field.yaml').read_text())
        self.assertEqual(set(field['near_order']), set(realign_tool.TARGETS))
        robot = get_package_share_path('training_control') / 'urdf/controlled_robot.urdf.xacro'
        with TemporaryDirectory() as out, patch.dict(sim.__globals__, {
                'prepare_field': Mock(return_value=(Path(out) / 'test.sdf', field))}):
            ctx.launch_configurations.update(gui='false', sensors='true', dataset='false',
                                             robot_xacro=str(robot), seed='7', bar_gap='1.0',
                                             run_directory=out)
            for spawn in ('pickup', 'start'):
                for target, y in zip(field['near_order'], field['storage_columns'], strict=True):
                    with self.subTest(spawn=spawn, target=target):
                        ctx.launch_configurations.update(spawn=spawn, target_class=target)
                        for args in includes:
                            self.assertEqual(args['target_class'].perform(ctx), target)
                            self.assertEqual(args['spawn'].perform(ctx), spawn)
                        create = sim(ctx)[-1]
                        cmd = [perform_substitutions(ctx, arg) for arg in create.cmd[1:]]
                        xy = [float(cmd[cmd.index(flag) + 1]) for flag in ('-x', '-y')]
                        expected = ([field['storage_rows'][0] - .445, y]
                                    if spawn == 'pickup' else field['start_center'])
                        self.assertEqual(xy, expected)

    def test_selected_class_reaches_locator_only(self):
        for target, label in realign_tool.TARGETS.items():
            with self.subTest(target=target), patch('realign_tool.subprocess.Popen') as popen, \
                    patch('return_pickup.drive', return_value=True), patch('return_pickup.align'):
                n = Mock(stable=6, stationary=True)
                n.count_publishers.return_value = 0
                self.assertTrue(return_pickup.run(n, target))
                self.assertIn(label, n.help_text)
                locator, detector = [call.args[0] for call in popen.call_args_list]
                self.assertTrue(locator[1].endswith('locate_cargo.py'))
                self.assertIn(f'target_class:={target}', locator)
                self.assertTrue(detector[1].endswith('detect_cargo.py'))
                self.assertNotIn(f'target_class:={target}', detector)
                n.create_client.assert_not_called()

    def test_invalid_class_never_starts_control(self):
        with patch('return_pickup.rclpy.init') as init, patch('sys.stderr'):
            with self.assertRaises(SystemExit) as exc:
                return_pickup.main(['--target', 'unknown'])
            self.assertEqual(exc.exception.code, 2)
            init.assert_not_called()

    def test_simulation_owns_only_detector_and_viewer(self):
        from launch.actions import ExecuteProcess
        with (patch('b1.os.execvp') as launch, patch('b1.os.access', return_value=True),
              patch.dict('os.environ', DISPLAY=':0'), patch('sys.stdout', new=StringIO()) as log):
            b1.main(['1'])
            cmd = launch.call_args.args[1]
            self.assertIn('--target food --shared-yolo', log.getvalue())
            self.assertIn('label:=食品箱 · food', cmd)
            ld = runpy.run_path(cmd[2])['generate_launch_description']()
            ctx = LaunchContext()
            ctx.launch_configurations['label'] = '食品箱 · food'
            procs = [[perform_substitutions(ctx, part) for part in action.cmd]
                     for action in ld.entities if isinstance(action, ExecuteProcess)]
            self.assertEqual([Path(cmd[1]).name for cmd in procs], ['detect_cargo.py', 'camera_view.py'])
            weights = get_package_share_path('training_vision') / 'models/b1_v5n.pt'
            self.assertTrue(weights.is_file())
            self.assertIn(f'model:={weights}', procs[0])
            self.assertIn('__node:=b1_cargo_detector', procs[0])
            self.assertIn('食品箱 · food', procs[1])
            backup = ROOT / 'src/training_vision/models/b1_v4.pt'
            b1.main(['3', '--model', str(backup), '--imgsz', '512', '--half', '--confidence', '0.25'])
            self.assertIn(f'b1_model:={backup}', launch.call_args.args[1])
            self.assertIn('b1_conf:=0.25', launch.call_args.args[1])
            self.assertIn('b1_size:=512', launch.call_args.args[1])
            self.assertIn('b1_half:=true', launch.call_args.args[1])
            b1.main(['1', '--no-preview'])
            self.assertIn('control.launch.py', launch.call_args.args[1])
            self.assertIn('--target food --no-preview', log.getvalue())
