import unittest

from run_pelvis_leg_markers import model_cases, paths_for


class PelvisLegMarkerRunnerTests(unittest.TestCase):
    def test_all_cases_are_in_canonical_gender_side_order(self):
        self.assertEqual(
            model_cases('all', 'right'),
            [('male', 'right'), ('male', 'left'), ('female', 'right'), ('female', 'left')],
        )

    def test_single_case_respects_gender_and_side(self):
        self.assertEqual(model_cases('female', 'left'), [('female', 'left')])

    def test_styles_use_distinct_scene_and_geometry_directories(self):
        regular = paths_for('mikneesota', 'male', 'right')
        aruco = paths_for('aruco', 'male', 'right')
        self.assertEqual(regular['source'], aruco['source'])
        self.assertNotEqual(regular['geometry'], aruco['geometry'])
        self.assertNotEqual(regular['blend'], aruco['blend'])
        self.assertTrue(str(aruco['blend']).endswith('pelvis_leg_male_right_aruco.blend'))


if __name__ == '__main__':
    unittest.main()