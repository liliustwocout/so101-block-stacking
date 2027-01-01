"""Chạy như ngoài đời: 30 lệnh mỗi giây, model nghĩ mất thời gian, và đo tay giật tới đâu."""
import contextlib
import io
import itertools
import time
import unittest
from pathlib import Path

import numpy as np

import live
from arm import REST
from sim import SO101Sim

START = np.array([*REST, 0.0])


def turning(speed, wrong=0):
    """Người lái giả: xoay đế đều `speed` độ/giây. Mỗi lần nhìn lại nói lệch đi `wrong` độ, lần lệch lên lần lệch xuống."""
    sides = itertools.cycle((1, -1))

    def pilot(state, pictures):
        pilot.looked.append(robot.data.time)
        orders = np.tile(START, (20, 1))
        orders[:, 0] += speed * (robot.data.time + np.arange(1, 21) / 10) + wrong * next(sides)
        return orders

    robot = SO101Sim()
    robot.connect()
    robot.sent, send = [], robot.send_action
    robot.send_action = lambda order: (robot.sent.append((robot._clock, order["shoulder_pan.pos"])), send(order))
    pilot.looked = []
    return robot, pilot


def drive(robot, pilot, pause, ahead, seconds=5):
    return live.drive(robot, lambda: None, pilot, itertools.repeat(pause), ahead, lambda: False, seconds)


class Driving(unittest.TestCase):
    def test_orders_go_out_thirty_times_a_second(self):
        for ahead in (False, True):
            robot, pilot = turning(10)
            drive(robot, pilot, 0, ahead)
            gaps = np.diff([when for when, _ in robot.sent])
            np.testing.assert_allclose(gaps, 1 / 30, atol=1e-6)
            self.assertGreaterEqual(len(robot.sent), 5 * 30 - 1)

    def test_a_short_thought_fits_inside_one_beat(self):
        robot, pilot = turning(10)
        ride = drive(robot, pilot, 0.014, ahead=False)
        self.assertEqual(ride.still, 0)
        self.assertLess(np.diff([when for when, _ in robot.sent]).max(), 0.05)

    def test_the_arm_waits_while_the_model_thinks(self):
        robot, pilot = turning(10)
        ride = drive(robot, pilot, 0.4, ahead=False)
        gaps = np.diff([when for when, _ in robot.sent])
        self.assertAlmostEqual(gaps.max(), 0.4 + 1 / 30, places=2)  # lệnh cuối giữ hết nhịp của nó, rồi mới tới 0,4 giây nghĩ
        self.assertAlmostEqual(ride.still, len(pilot.looked) * (0.4 - 1 / 30), places=2)

    def test_thinking_ahead_never_stops_once_moving(self):
        robot, pilot = turning(10)
        ride = drive(robot, pilot, 0.4, ahead=True)
        self.assertAlmostEqual(ride.still, 0.4, delta=0.04)  # chỉ lần đầu là phải đợi
        np.testing.assert_allclose(np.diff([when for when, _ in robot.sent]), 1 / 30, atol=1e-6)
        np.testing.assert_allclose(np.diff(pilot.looked), 1, atol=0.04)
        # lệnh cũ 0,4 giây thì phải bỏ phần đã qua: đoạn mới nối đúng chỗ, tay vẫn xoay đều
        np.testing.assert_allclose(np.diff([angle for _, angle in robot.sent])[5:], 10 / 30, atol=0.02)
        self.assertLess(max(ride.jumps), 0.1)

    def test_running_out_of_orders_counts_as_standing_still(self):
        robot, pilot = turning(10)
        ride = drive(robot, pilot, 2.5, ahead=True, seconds=8)  # một đoạn chỉ dài 2 giây
        self.assertGreater(ride.still, 2.5 + 0.4)

    def test_two_plans_that_disagree_show_up_as_a_jump(self):
        for ahead in (False, True):
            robot, pilot = turning(10, wrong=2)
            self.assertGreater(np.median(drive(robot, pilot, 0.1, ahead).jumps), 1)

    def test_it_stops_when_the_job_is_done(self):
        for ahead in (False, True):
            robot, pilot = turning(10)
            live.drive(robot, lambda: None, pilot, itertools.repeat(0.1), ahead, lambda: robot.data.time > 2, 40)
            self.assertLess(robot.data.time, 4)


class Smoothness(unittest.TestCase):
    """Đường đi của đầu kẹp, 50 điểm mỗi giây, tính bằng mm."""

    @staticmethod
    def path(speeds):
        return np.column_stack([np.cumsum(speeds) / 50, np.zeros((len(speeds), 2))])

    def test_a_steady_move_has_no_hitch(self):
        ramp = np.sin(np.linspace(0, np.pi, 200)) * 150
        self.assertEqual(live.hitches(self.path(ramp)), 0)

    def test_each_stop_in_the_middle_is_a_hitch(self):
        speeds = np.full(300, 100.0)
        speeds[80:100] = speeds[200:220] = 0
        self.assertEqual(live.hitches(self.path(speeds)), 2)

    def test_creeping_is_not_a_hitch(self):
        self.assertEqual(live.hitches(self.path(5 + 5 * np.sin(np.arange(300)))), 0)

    def test_a_long_rest_is_not_a_hitch(self):
        speeds = np.full(300, 100.0)
        speeds[80:220] = 0  # dừng gần 3 giây: đang đóng kẹp hay đã xong việc
        self.assertEqual(live.hitches(self.path(speeds)), 0)

    def test_a_deep_slowdown_is_a_hitch_even_without_a_full_stop(self):
        speeds = np.full(300, 100.0)
        speeds[80:86] = 40
        self.assertEqual(live.hitches(self.path(speeds)), 1)

    def test_standing_still_does_not_make_a_ride_look_smoother(self):
        shaky = np.concatenate([100 + 20 * np.sin(np.arange(300)), np.linspace(100, 0, 50)])  # dừng êm, để cú dừng không tính là giật
        rested = live.jerk(self.path(np.concatenate([shaky, np.zeros(600)])))
        self.assertAlmostEqual(rested / live.jerk(self.path(shaky)), 1, delta=0.1)

    def test_an_arm_that_never_moves_has_no_jerk(self):
        self.assertEqual(live.jerk(self.path(np.zeros(100))), 0)

    def test_shaking_has_more_jerk(self):
        calm = np.full(300, 100.0)
        shaky = calm + 20 * np.sin(np.arange(300))
        self.assertLess(live.jerk(self.path(calm)), 0.01)
        self.assertGreater(live.jerk(self.path(shaky)), 1)


class Thinking(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).parent / "bai_mau_500_moi").exists(), "cần bài mẫu, chạy record.py trước")
    def test_thoughts_are_timed_at_the_pace_of_a_real_ride(self):
        """Card nghỉ giữa hai lần thì chậm lại, nên đo dồn dập là ra số đẹp hơn thật."""
        begun = []
        spent = live.time_thoughts(lambda state, pictures: begun.append(time.perf_counter()), Path(__file__).parent / "bai_mau_500_moi", rounds=3, every=0.2)
        self.assertEqual(len(spent), 3)
        self.assertGreater(np.diff(begun).min(), 0.18)

    def test_a_scene_always_gets_the_same_delays(self):
        spent = [0.1, 0.2, 0.3]
        first, again = ([*itertools.islice(live.pauses(spent, 7), 20)] for _ in range(2))
        self.assertEqual(first, again)
        self.assertEqual(set(first), set(spent))


class Summary(unittest.TestCase):
    def test_hitches_are_counted_per_metre_not_per_minute(self):
        """Đứng đợi lâu thì phút dài ra, chia theo phút là model chậm lại được số đẹp."""
        row = {"cảnh": 1, "cách lái": "wait", "đạt": True, "thời gian (giây)": 20, "đứng đợi (giây)": 0, "đường đi (m)": 2, "khựng (lần)": 10,
               "độ giật (m/s³)": 5, "lệnh nhảy (độ, giữa)": 1, "lệnh nhảy (độ, 95%)": 2}
        slow = {**row, "nghĩ (ms)": 436, "thời gian (giây)": 40, "đứng đợi (giây)": 20}
        with contextlib.redirect_stdout(io.StringIO()) as said:
            live.summary([{**row, "nghĩ (ms)": 17}, slow])
        self.assertEqual(said.getvalue().count("khựng 5.0 lần/m"), 2)
        self.assertIn("436 ms", said.getvalue())


if __name__ == "__main__":
    unittest.main()
