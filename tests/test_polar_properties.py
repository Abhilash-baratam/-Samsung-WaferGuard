import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from waferguard.features.polar import (
    angular_histogram,
    polar_coordinates,
    radial_histogram,
)


@given(
    height=st.integers(min_value=1, max_value=100),
    width=st.integers(min_value=1, max_value=100),
)
def test_radius_range(height, width):

    wafer = np.ones((height, width), dtype=np.uint8)

    radius, _ = polar_coordinates(wafer)

    assert np.all(radius >= 0)
    assert np.all(radius <= 1)


@given(
    height=st.integers(min_value=1, max_value=100),
    width=st.integers(min_value=1, max_value=100),
)
def test_angle_range(height, width):

    wafer = np.ones((height, width), dtype=np.uint8)

    _, theta = polar_coordinates(wafer)

    assert np.all(theta > -np.pi)
    assert np.all(theta <= np.pi)


@given(
    height=st.integers(min_value=1, max_value=50),
    width=st.integers(min_value=1, max_value=50),
)
def test_histogram_properties(height, width):

    wafer = np.full((height, width), 2, dtype=np.uint8)

    radial = radial_histogram(wafer)
    angular = angular_histogram(wafer)

    assert radial.shape == (10,)
    assert angular.shape == (16,)

    assert np.all(radial >= 0)
    assert np.all(radial <= 1)

    assert np.all(angular >= 0)
    assert np.all(angular <= 1)

    assert np.isclose(angular.sum(), 1.0)
