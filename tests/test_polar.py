import numpy as np

from waferguard.features.polar import (
    angular_histogram,
    extract_polar_features,
    line_ness,
    polar_coordinates,
    radial_histogram,
)


def test_center_coordinates():
    wafer = np.ones((5, 5), dtype=np.uint8)

    radius, theta = polar_coordinates(wafer)

    assert radius[2, 2] == 0
    assert theta[2, 2] == 0


def test_even_size_wafer():
    wafer = np.ones((4, 4), dtype=np.uint8)

    radius, theta = polar_coordinates(wafer)

    assert radius.shape == (4, 4)
    assert theta.shape == (4, 4)
    assert np.isclose(radius[1, 1], radius[2, 2])


def test_no_defects():
    wafer = np.ones((5, 5), dtype=np.uint8)

    assert np.all(radial_histogram(wafer) == 0)
    assert np.all(angular_histogram(wafer) == 0)
    assert line_ness(wafer) == 0


def test_empty_wafer():
    wafer = np.zeros((5, 5), dtype=np.uint8)

    radius, _ = polar_coordinates(wafer)

    assert np.all(radius == 0)
    assert np.all(radial_histogram(wafer) == 0)
    assert np.all(angular_histogram(wafer) == 0)


def test_angle_boundary():
    wafer = np.ones((5, 5), dtype=np.uint8)
    wafer[2, 0] = 2

    _, theta = polar_coordinates(wafer)

    assert np.isclose(theta[2, 0], np.pi)
    assert angular_histogram(wafer)[-1] == 1


def test_scratch_line_ness():
    wafer = np.ones((10, 10), dtype=np.uint8)
    wafer[5, :] = 2

    assert line_ness(wafer) > 0.9


def test_feature_shapes():
    wafer = np.ones((5, 5), dtype=np.uint8)

    features = extract_polar_features(wafer)

    assert features["radial"].shape == (10,)
    assert features["angular"].shape == (16,)
    assert isinstance(features["line_ness"], float)


def test_center_defect():
    wafer = np.ones((11, 11), dtype=np.uint8)
    wafer[5, 5] = 2

    radial = radial_histogram(wafer)

    assert radial[0] > 0
    assert np.all(radial[1:] == 0)
