# 【文件职责】测试吸取仅在轨迹结束与停稳后开吸盘，失败不吸取，抬升与反馈正确。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Exercise the actual ROS message conversions without contacting Gazebo."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import arm_pose
import pickup
from pickup import Pickup, Bool, JointState, SetBool, GoalStatus, FollowJointTrajectory, make_goal


class PickupTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('pickup.print'))
        self.enterContext(patch('pickup.ActionClient'))
        self.tool = Pickup(Mock())
        self.tool.on_seal(Bool(data=False))
        self.events = []
        self.tool.valve.call_async.side_effect = self.set_valve
        self.tool.arm.send_goal_async.side_effect = self.send
        self.enterContext(patch('pickup.rclpy.spin_once', side_effect=self.sample))
        self.clock = 0
        self.status = GoalStatus.STATUS_SUCCEEDED

    def set_valve(self, req):
        if req.data:
            self.assertTrue(self.tool.ready)
        self.events.append(req.data)
        self.tool.on_seal(Bool(data=req.data))
        future = Mock()
        future.result.return_value = SetBool.Response(success=True)
        return future

    def send(self, goal):
        self.events.append(list(goal.trajectory.points[0].positions))
        handle = Mock(accepted=True)
        result = FollowJointTrajectory.Impl.GetResultService.Response()
        result.status = self.status
        handle.get_result_async.return_value.result.return_value = result
        response = Mock()
        response.result.return_value = handle
        return response

    def sample(self, *args, **kwargs):
        self.clock += 50_000_000
        msg = JointState()
        msg.header.stamp.nanosec = self.clock
        msg.name = list(reversed(self.tool.targets))
        msg.position = [self.tool.targets[n] for n in msg.name]
        msg.velocity = [0.] * len(msg.name)
        if self.clock == 150_000_000:
            msg.velocity[0] = .2
        self.tool.on_joint(msg)

    def test_open_after_settle_only(self):
        self.tool.run()
        self.assertEqual(self.events, [False, *[make_goal(n)['trajectory']['points'][0]['positions']
                                                 for n in ('approach', 'pickup')], True])
        self.assertEqual(self.clock, 400_000_000)

    def test_no_release_of_existing_cargo(self):
        self.tool.on_seal(Bool(data=True))
        with self.assertRaisesRegex(RuntimeError, '已经吸住'):
            self.tool.run()
        self.assertEqual(self.events, [])

    def test_aborted_motion_never_enables(self):
        self.status = GoalStatus.STATUS_ABORTED
        with self.assertRaisesRegex(RuntimeError, '执行失败'):
            self.tool.run()
        self.assertNotIn(True, self.events)

    def test_bad_feedback_resets_window(self):
        self.tool.targets = {'arm_1_joint': .0}
        self.sample()
        self.clock += 160_000_000
        self.sample()
        self.assertFalse(self.tool.ready)
        self.tool.on_joint(JointState())
        self.assertIsNone(self.tool.since)

    def test_gap_only_after_sealing(self):
        with patch('pickup.rclpy') as ros, patch('pickup.Pickup', return_value=self.tool), \
                patch('pickup.report_gap') as report:
            ros.spin_once.side_effect = self.sample
            self.assertEqual(pickup.main(), 0)
            self.assertTrue(self.tool.sealed)
            report.assert_called_once_with('吸附后')
            report.reset_mock()
            self.assertEqual(pickup.main(), 1)  # already carrying a box
            report.assert_not_called()


class LiftReportTests(unittest.TestCase):
    def test_lift_requires_successful_action(self):
        success = 'Goal finished with status: SUCCEEDED'
        for lines, code in [(['    error_code: 0', success], 0),
                            (['    error_code: -1', success], 1),
                            (['Goal finished with status: ABORTED'], 1),
                            (['Goal was rejected.'], 1)]:
            with self.subTest(lines=lines), patch.object(sys, 'argv', ['arm_pose.py', 'lift']), \
                    patch('arm_pose.subprocess.Popen') as popen, patch('arm_pose.print'), \
                    patch('arm_pose.report_gap') as report, patch('arm_pose.report_joints'):
                process = popen.return_value.__enter__.return_value
                process.stdout, process.returncode = lines, 0
                self.assertEqual(arm_pose.main(), code)
                if code == 0:
                    report.assert_called_once_with('抬升后')
                else:
                    report.assert_not_called()

    def test_non_lift_requires_successful_action(self):
        for pose in ('home', 'approach', 'pickup'):
            with self.subTest(pose=pose), patch.object(sys, 'argv', ['arm_pose.py', pose]), \
                    patch('arm_pose.subprocess.Popen') as popen, patch('arm_pose.print') as output, \
                    patch('arm_pose.report_joints') as feedback, patch('arm_pose.report_gap') as gap:
                process = popen.return_value.__enter__.return_value
                process.stdout = ['error_code: 0', 'Goal finished with status: SUCCEEDED']
                process.returncode = 0
                self.assertEqual(arm_pose.main(), 0)
                feedback.assert_called_once_with(arm_pose.goal_targets(make_goal(pose)))
                gap.assert_not_called()
                self.assertTrue(any('成功（SUCCEEDED）' in c.args[0] for c in output.call_args_list))
                process.stdout = ['Goal finished with status: ABORTED', 'error_code: -4']
                self.assertEqual(arm_pose.main(), 1)

    def test_joint_report_matches_by_name_and_marks_missing(self):
        targets = arm_pose.goal_targets(make_goal('lift'))
        names = list(reversed(targets))
        msg = JointState(name=names, position=[targets[name] for name in names],
                         velocity=[0.] * 4)
        text = arm_pose.joint_report(msg, targets)
        self.assertIn('最大绝对误差 0.00000 rad', text)
        self.assertIn('关节1 底座回转', text)
        msg.position[0] += .04
        self.assertIn('位置验收：未通过', arm_pose.joint_report(msg, targets))
        msg.position = list(msg.position[:-1])
        self.assertIn('反馈不完整', arm_pose.joint_report(msg, targets))

    def test_status_mode_only_reads_joint_state(self):
        with patch.object(sys, 'argv', ['arm_pose.py', 'status', '--target', 'lift']), \
                patch('arm_pose.report_joints', return_value=True) as report, \
                patch('arm_pose.subprocess') as process:
            self.assertEqual(arm_pose.main(), 0)
            report.assert_called_once_with(arm_pose.goal_targets(make_goal('lift')))
            process.Popen.assert_not_called()
            process.run.assert_not_called()

    def test_dry_run_does_not_measure_or_move(self):
        with patch.object(sys, 'argv', ['arm_pose.py', 'lift', '--dry-run']), \
                patch('arm_pose.subprocess') as proc, patch('arm_pose.print'):
            self.assertEqual(arm_pose.main(), 0)
            proc.Popen.assert_not_called()
            proc.run.assert_not_called()

    def test_diagnostic_is_independent_of_motion(self):
        with patch('arm_pose.subprocess.run') as run, patch('arm_pose.print') as output:
            run.return_value.stdout = 'cargo_3  吸盘口至箱顶间隙 8.34 mm'
            arm_pose.report_gap('吸附后')
            self.assertEqual(run.call_args.args[0][-3:], ['--once', '--cargo', 'auto'])
            self.assertIn('【吸附后】cargo_3  吸盘口至箱顶间隙 8.34 mm', output.call_args.args[0])
            run.side_effect = subprocess.TimeoutExpired('test', 8)
            arm_pose.report_gap('抬升后')
            self.assertIn('【抬升后】间隙未知', output.call_args.args[0])
