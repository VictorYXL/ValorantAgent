"""Run with python -m unittest utils.test_joint_goals from repo/."""

import unittest

from . import joint_goals, trial_goals
from .goal_methods import METHODS, WEAPON, resolve


class JointGoalsTest(unittest.TestCase):
    def test_methods(self):
        legacy = trial_goals.encode(WEAPON)
        for index, method in enumerate(METHODS, 1):
            goal = {"task_id": "acquire", "params": {"item_id": "weapon", "method": method}}
            self.assertEqual(resolve(goal, joint_goals, METHODS), (goal, legacy + [index]))
            self.assertEqual(resolve(goal, trial_goals, method), (goal, legacy))
            with self.assertRaises(ValueError):
                resolve(goal, trial_goals, METHODS[-index])
        with self.assertRaises(ValueError):
            resolve(WEAPON, joint_goals, METHODS)
        for extra in ([], [0], [True], [-1], [3], [1, 2]):
            with self.assertRaises(ValueError):
                joint_goals.decode(legacy + extra)

    def test_other_goals(self):
        for task, items in (("acquire", ("orb", "spike")), ("release", ("primary", "secondary", "spike"))):
            for item in items:
                goal = {"task_id": task, "params": {"item_id": item}}
                ids = trial_goals.encode(goal)
                self.assertEqual(resolve(goal, joint_goals, METHODS), (goal, ids + [0]))
                with self.assertRaises(ValueError):
                    joint_goals.decode(ids + [1])
