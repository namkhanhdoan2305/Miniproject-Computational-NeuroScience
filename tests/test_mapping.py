import unittest

from src.mapping import cluster_test
from tests.synthetic import make_dataset


class MappingTests(unittest.TestCase):
    def test_cluster_test_finds_planted_pz_effect_around_400ms(self):
        ds = make_dataset(n_subjects=10)
        df = cluster_test(ds.epochs * 1e-6, ds.y, ds.groups, ds.channels, ds.sfreq, ds.times, n_permutations=200)
        sig = df[df.p_value < 0.05]
        self.assertFalse(sig.empty)
        self.assertIn("Pz", sig.iloc[0].channels)
        self.assertLess(sig.iloc[0].t_start_ms, 400)
        self.assertGreater(sig.iloc[0].t_end_ms, 400)


if __name__ == "__main__":
    unittest.main()
