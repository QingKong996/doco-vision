import unittest

import numpy as np
from sklearn.linear_model import Ridge

import shape


class ShapeTests(unittest.TestCase):
    def test_reflection_reverses_only_horizontal_offsets(self):
        rng = np.random.default_rng(7)
        n = 72
        even = rng.normal(0, .05, (n, 1811)).astype(np.float32)
        odd = rng.normal(0, .05, (n, 1804)).astype(np.float32)
        y = rng.normal(0, .15, (n, 6)).astype(np.float32)
        y[:, 4] = rng.uniform(.2, .85, n)
        model = dict(border_even=np.zeros((1, 1811, 5), np.float32),
                     border_bias=np.zeros((1, 5), np.float32), border_odd=np.zeros((1, 1804), np.float32))
        params = shape.solve(0, (even, odd, y), model, count=10)
        model.update({"curve_0_" + k: v for k, v in params.items()})
        first, second = shape.kernel(even, odd, params["center"], params["u"], params["v"])
        weights = (2*y[:, 4]).clip(.35, 1.)
        dx = Ridge(alpha=2.5, fit_intercept=False).fit(second, y[:, 0], sample_weight=weights)
        other = Ridge(alpha=2.5).fit(first, y[:, 1:4], sample_weight=weights)
        expected = np.column_stack((dx.predict(second), other.predict(first)))
        labels = np.zeros(n, int)
        actual = shape.shift(even, odd, labels, model)
        np.testing.assert_allclose(actual, expected, atol=1.e-5)
        self.assertEqual(model["curve_0_u"].dtype, np.float32)
        active = model["curve_0_v"]
        np.testing.assert_array_equal(shape.shift(even, odd, labels, model), actual)
        self.assertIs(model["curve_0_v"], active)
        np.testing.assert_allclose(shape.shift(even, -odd, labels, model),
                                   actual * [-1, 1, 1, 1], atol=1.e-5)

    def test_missing_class_kernel_preserves_linear_adjustment(self):
        even = np.zeros((3, 1811), np.float32)
        odd = np.ones((3, 1804), np.float32)
        model = dict(border_even=np.zeros((2, 1811, 5), np.float32),
                     border_bias=np.ones((2, 5), np.float32), border_odd=np.zeros((2, 1804), np.float32))
        delta = shape.shift(even, odd, np.array([0, 1, 1]), model)
        np.testing.assert_array_equal(delta, np.tile([0, 1, 1, 1], (3, 1)))
