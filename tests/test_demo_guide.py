# 【文件职责】测试阶段交接、V5n 校验、就绪判断、逐步确认和日志提示。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""演示提示的回归测试：成功才交接下一阶段，不启动真实控制器。"""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import arm_pose
import demo
import demo_observe
import demo_steps


class DemoGuideTests(unittest.TestCase):
    def test_b1_demo_verifies_the_weight_it_launches(self):
        manifest = 'training_records/b1_v5/model.sha256'
        _, model = (demo_steps.ROOT / manifest).read_text().split()
        self.assertEqual(model, 'src/training_vision/models/b1_v5n.pt')
        for status in (0, 1):
            with self.subTest(status=status), patch('demo.subprocess.run') as verify, \
                    patch('demo.os.execv') as launch:
                verify.return_value.returncode = status
                result = demo.main(['b1'])
                verify.assert_called_once_with(['sha256sum', '-c', manifest], stdout=demo.subprocess.DEVNULL)
                if status == 0:
                    cmd = launch.call_args.args[1]
                    self.assertEqual(cmd[cmd.index('--model') + 1], model)
                else:
                    self.assertEqual(result, 1)
                    launch.assert_not_called()

    def test_startup_handoff_depends_on_active_controllers(self):
        for ready in (False, True):
            with self.subTest(ready=ready), patch('demo.subprocess.Popen') as spawn, \
                    patch('demo.controllers_ready', return_value=ready), \
                    patch('demo.operate', return_value=0) as operate:
                proc = spawn.return_value
                proc.poll.return_value = None
                self.assertEqual(demo.launch_stage('a3'), 0 if ready else 1)
                if ready:
                    operate.assert_called_once_with(proc, 'a3', None)
                else:
                    operate.assert_not_called()
                proc.send_signal.assert_called_once_with(demo.signal.SIGINT)

    def test_stage_listing_without_launch(self):
        with patch('demo.subprocess.Popen') as launch, patch('demo.os.execv') as execute:
            for number, stage in enumerate(('a2', 'a3', 'a4', 'b1'), start=1):
                with self.subTest(stage=stage), redirect_stdout(StringIO()) as screen:
                    self.assertEqual(demo.main([stage, '--terminals']), 0)
                    title, code = screen.getvalue().splitlines()
                    self.assertIn(f'终端 {number} · {stage.upper()}', title)
                    self.assertEqual(code, demo_steps.command(f'python3 tools/demo.py {stage}'))
            launch.assert_not_called()
            execute.assert_not_called()

    def test_next_command_appears_after_launch_exits(self):
        cases = [
            ('a2', ['d'], 'a3'), ('a3', ['a', 'l', ''], 'a4'),
            ('a4', ['g', 'l', 'v', ''], 'b1'),
            ('b1', ['r', 'q'], None), ('b1', ['r', 'g', 'l', 'v', ''], None),
        ]
        with TemporaryDirectory() as directory, patch('demo.ROOT', Path(directory)):
            for stage, keys, following in cases:
                with self.subTest(stage=stage, keys=keys), redirect_stdout(StringIO()) as screen, \
                        patch('builtins.input', side_effect=keys), patch('demo.subprocess.Popen') as launch, \
                        patch('demo.controllers_ready', return_value=True), \
                        patch('demo.run_alignment', return_value=0), patch('demo.subprocess.run') as action:
                    proc = launch.return_value
                    proc.poll.return_value = None
                    proc.wait.side_effect = lambda: print('仿真已退出')
                    action.return_value.returncode = 0
                    self.assertEqual(demo.run_launch([], stage), 0)
                    tail = screen.getvalue().split('仿真已退出\n')[1].splitlines()
                    if following:
                        self.assertIn(f'下一步 · 终端 {demo_steps.TERMINALS[following]}', tail[0])
                        self.assertEqual(tail[1:], [demo_steps.command(f'python3 tools/demo.py {following}')])
                    else:
                        self.assertEqual(tail, ['B1 演示结束。'])

    def test_incomplete_stage_does_not_announce_handoff(self):
        with TemporaryDirectory() as directory, patch('demo.ROOT', Path(directory)):
            for keys, exit_code in [(['q'], 0), (['a'], 1)]:
                with self.subTest(keys=keys), redirect_stdout(StringIO()) as screen, \
                        patch('builtins.input', side_effect=keys), patch('demo.subprocess.Popen') as launch, \
                        patch('demo.controllers_ready', return_value=True), patch('demo.subprocess.run') as action:
                    launch.return_value.poll.return_value = None
                    action.return_value.returncode = 1
                    self.assertEqual(demo.launch_stage('a3'), exit_code)
                    self.assertNotIn('下一步', screen.getvalue())

    def test_a3_waits_for_operator_after_lift(self):
        for lift_status in (0, 1):
            with self.subTest(lift_status=lift_status), TemporaryDirectory() as directory, \
                    patch('demo.ROOT', Path(directory)), patch('demo.subprocess.Popen') as launch, \
                    patch('demo.controllers_ready', return_value=True), patch('demo.subprocess.run') as action, \
                    patch('demo.show_stage') as handoff:
                proc = launch.return_value
                proc.poll.return_value = None
                action.side_effect = [SimpleNamespace(returncode=0), SimpleNamespace(returncode=lift_status)]
                replies = iter(['a', 'l', ''])

                def answer(prompt):
                    reply = next(replies)
                    if reply == '':
                        self.assertIn('回车结束 A3', prompt)
                        self.assertEqual(action.call_args.args[0][2], 'lift')
                        proc.send_signal.assert_not_called()
                        handoff.assert_not_called()
                    return reply

                with patch('builtins.input', side_effect=answer) as keyboard:
                    self.assertEqual(demo.launch_stage('a3'), lift_status)
                self.assertEqual(keyboard.call_count, 3)
                proc.send_signal.assert_called_once_with(demo.signal.SIGINT)
                self.assertEqual(handoff.called, lift_status == 0)

    def test_stage_actions_require_separate_operator_input(self):
        proc = Mock()
        proc.poll.return_value = None
        for keys, status, expected in [
                (['l', 'q'], None, []), (['g', 'q'], None, ['tools/pickup.py']),
                (['g'], 1, ['tools/pickup.py']),
                (['g', 'l', 'v', ''], 0, ['tools/pickup.py', 'tools/arm_pose.py', 'tools/demo.py'])]:
            with self.subTest(keys=keys), patch('builtins.input', side_effect=keys), \
                    patch('demo.subprocess.run') as action:
                action.return_value.returncode = status or 0
                self.assertEqual(demo.operate(proc, 'a4'), status)
                self.assertEqual([c.args[0][1] for c in action.call_args_list], expected)

    def test_b1_keeps_alignment_and_escape_results_then_quits_before_pickup(self):
        # 在子进程回放控制台消息，覆盖精简输出；不接入 ROS 或 Gazebo。
        lines = ['[INFO] 深度图订阅 RELIABLE，仅保留最新帧',
                 '[INFO] 直行入位。位置误差 20 cm，转心偏移=0.18 m',
                 '[INFO] 直行入位。位置误差 15 cm，转心偏移=0.18 m',
                 '[WARN] 路线受阻，重新规划', '[INFO] 分段撤离',
                 '[INFO] 仪器箱已对准，连续 6 帧通过，底盘已停稳。']
        proc = Mock()
        proc.poll.return_value = None
        with patch('builtins.input', side_effect=['r', 'q']), redirect_stdout(StringIO()) as screen, \
                patch('demo.subprocess.run') as action:
            cmd = [sys.executable, '-c', 'import sys; print("\\n".join(sys.argv[1:]))', *lines]
            self.assertEqual(demo.operate(proc, 'b1', cmd), 0)
            action.assert_not_called()
        output = screen.getvalue()
        self.assertEqual(output.count('直行入位'), 1)
        self.assertNotIn('订阅 RELIABLE', output)
        for message in ('[WARN] 路线受阻，重新规划', '分段撤离', '连续 6 帧通过'):
            self.assertIn(message, output)

    def test_observed_angles_follow_joint_names_and_distinguish_error(self):
        from control_msgs.msg import JointTrajectoryControllerState

        msg = JointTrajectoryControllerState(joint_names=['arm_3_joint', 'arm_1_joint'])
        msg.feedback.positions = [0.7, 0.2]
        msg.error.positions = [-0.1]
        for view, values in [('arm-feedback', ['+0.20000', '—', '+0.70000', '—']),
                             ('arm-error', ['—', '—', '-0.10000', '—'])]:
            with self.subTest(view=view), redirect_stdout(StringIO()) as screen:
                node = Mock()
                demo_observe.watch(node, view)
                _, topic, callback, _ = node.create_subscription.call_args.args
                self.assertEqual(topic, '/arm_controller/controller_state')
                callback(msg)
                for label, value in zip(arm_pose.JOINT_LABELS.values(), values, strict=True):
                    self.assertIn(f'{label} {value}', screen.getvalue())
                node.create_publisher.assert_not_called()

    def test_planning_window_selects_own_node_and_preserves_decisions(self):
        from rcl_interfaces.msg import Log

        node = Mock()
        demo_observe.watch(node, 'planning')
        _, topic, callback, _ = node.create_subscription.call_args.args
        self.assertEqual(topic, '/rosout')
        with redirect_stdout(StringIO()) as screen:
            callback(Log(name='another_node', msg='无关消息'))
            callback(Log(name='return_pickup', msg='左侧受阻，重新选面'))
            self.assertIn('左侧受阻，重新选面', screen.getvalue())
            self.assertNotIn('无关消息', screen.getvalue())

    def test_goal_window_distinguishes_canceled_and_succeeded_goals(self):
        from action_msgs.msg import GoalStatus, GoalStatusArray

        node = Mock()
        demo_observe.watch(node, 'arm-goals')
        _, topic, callback, _ = node.create_subscription.call_args.args
        self.assertEqual(topic, '/arm_controller/follow_joint_trajectory/_action/status')
        with redirect_stdout(StringIO()) as screen:
            callback(GoalStatusArray(status_list=[GoalStatus(status=GoalStatus.STATUS_CANCELED),
                                                  GoalStatus(status=GoalStatus.STATUS_SUCCEEDED)]))
            self.assertIn('已取消', screen.getvalue())
            self.assertIn('成功', screen.getvalue())

    def test_readiness_requires_active_controllers_and_b1_detector(self):
        import rclpy

        with patch.object(rclpy, 'init'), patch.object(rclpy, 'try_shutdown'), \
                patch.object(rclpy, 'create_node') as create, patch('demo.time.sleep'):
            node = create.return_value
            client = node.create_client.return_value
            future = client.call_async.return_value
            future.done.return_value = True
            future.result.side_effect = [
                SimpleNamespace(controller=[SimpleNamespace(name=n, state='inactive')
                                            for n in demo.CONTROLLERS]),
                SimpleNamespace(controller=[SimpleNamespace(name=n, state='active')
                                            for n in demo.CONTROLLERS]),
                SimpleNamespace(controller=[SimpleNamespace(name=n, state='active')
                                            for n in demo.CONTROLLERS]),
            ]
            node.get_publishers_info_by_topic.side_effect = [
                [], [], [SimpleNamespace(node_name='b1_cargo_detector')]]
            proc = Mock()
            proc.poll.return_value = None
            self.assertTrue(demo.controllers_ready(proc, detector=True))
            self.assertEqual(client.call_async.call_count, 3)
            node.destroy_node.assert_called_once()

    def test_guided_b1_uses_selected_station_and_detector(self):
        import b1

        with patch('b1.preview_enabled', return_value=True), \
                patch('b1.os.access', return_value=True), patch('demo.run_launch') as run:
            b1.main(['3', '--guide'])
        launch, stage, cmd = run.call_args.args
        self.assertEqual(stage, 'b1')
        self.assertIn('spawn:=3', launch)
        self.assertEqual(cmd[-3:], ['--target', 'instrument', '--shared-yolo'])
        self.assertTrue(run.call_args.kwargs['detector'])

    def test_next_code_loads_environment_in_new_terminal(self):
        with patch('builtins.print') as output:
            demo_steps.next_step(3, '验收', 'python3 tools/demo.py verify-lift')
        lines = [call.args[0] for call in output.call_args_list]
        self.assertIn('终端 3', lines[0])
        self.assertIn('source /opt/ros/jazzy/setup.bash && source install/setup.bash', lines[1])
        self.assertTrue(lines[1].endswith('python3 tools/demo.py verify-lift'))

    def test_arm_guided_next_step_requires_trajectory_and_feedback(self):
        for status, feedback in [('ABORTED', True), ('SUCCEEDED', False), ('SUCCEEDED', True)]:
            with self.subTest(status=status, feedback=feedback), \
                    patch('arm_pose.subprocess.Popen') as popen, \
                    patch('arm_pose.report_joints', return_value=feedback), \
                    patch('arm_pose.next_step') as handoff:
                process = popen.return_value.__enter__.return_value
                process.returncode = 0
                process.stdout = [f'Goal finished with status: {status}', 'error_code: 0']
                result = arm_pose.execute_goal('approach', arm_pose.make_goal('approach'), 'a3')
                if status == 'ABORTED':
                    self.assertEqual(result, 1)
                    handoff.assert_not_called()
                elif not feedback:
                    self.assertEqual(result, 1)
                    self.assertIn('status --target approach', handoff.call_args.args[2])
                else:
                    self.assertEqual(result, 0)
                    self.assertIn('lift --demo a3', handoff.call_args.args[2])

    def test_a4_progresses_only_after_sealed_feedback(self):
        import rclpy

        for sealed in (False, True):
            with self.subTest(sealed=sealed), patch.object(rclpy, 'init'), \
                    patch.object(rclpy, 'try_shutdown'), \
                    patch.object(rclpy, 'create_node') as create, \
                    patch('demo.subprocess.run') as action:
                create.return_value.create_subscription.side_effect = (
                    lambda kind, topic, cb, qos: cb(SimpleNamespace(data=sealed)))
                result = demo.verify_lift('a4')
                self.assertEqual(result, 0 if sealed else 1)
                action.assert_not_called()


if __name__ == '__main__':
    unittest.main()
