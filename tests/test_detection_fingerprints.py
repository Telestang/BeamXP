"""2026-11-14: Fingerprint reuse requires immutable storage, not just a flag."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest

from mesh_segmentation_transform import production_texture_detection as detection


def immutable_image():
    return np.frombuffer(bytes(range(120)), dtype=np.uint8).reshape(5, 8, 3)


def test_immutable_views_reuse_hashes_and_preserve_shape_stride_and_channel_identity():
    image = immutable_image()
    session = detection.ProductionDetectionSession()
    with patch.object(detection, "_array_fingerprint", wraps=detection._array_fingerprint) as hash_array:
        first = session.array_fingerprint(image)
        assert session.array_fingerprint(image.view()) == first
        assert session.array_fingerprint(image[:, :, :3]) == first
        assert hash_array.call_count == 1
        for view in (image[:, :, ::-1], image[:, ::2], image.reshape(8, 5, 3)):
            assert session.array_fingerprint(view) == detection._array_fingerprint(view)
            assert session.array_fingerprint(view) != first


@pytest.mark.parametrize("readonly", [False, True])
def test_mutable_owner_changes_are_seen_even_through_readonly_view(readonly):
    owner = immutable_image().copy()
    view = owner.view()
    view.flags.writeable = not readonly
    session = detection.ProductionDetectionSession()
    before = session.array_fingerprint(view)
    owner[0, 0, 0] = 250
    assert session.array_fingerprint(view) != before
    assert not session._fingerprints


def test_readonly_owning_array_can_be_made_writable_and_is_not_memoized():
    image = immutable_image().copy()
    image.flags.writeable = False
    session = detection.ProductionDetectionSession()
    before = session.array_fingerprint(image)
    image.flags.writeable = True
    image[0, 0, 0] = 250
    assert session.array_fingerprint(image) != before


def test_fingerprints_do_not_retain_images_or_records_after_owner_disposal():
    session = detection.ProductionDetectionSession()
    image = immutable_image()
    owner = weakref.ref(image.base)
    session.array_fingerprint(image)
    session.array_fingerprint(image[:, :, ::-1])
    assert len(session._fingerprints) == 2
    del image
    gc.collect()
    assert owner() is None
    assert not session._fingerprints


def test_concurrent_reads_and_equal_copies_keep_content_based_keys():
    session = detection.ProductionDetectionSession()
    image = immutable_image()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(session.array_fingerprint, [image] * 20))
    assert all(result == results[0] for result in results)
    assert session.array_fingerprint(image.copy()) == results[0]
    assert session.array_fingerprint(None) is None


def test_normal_evidence_reuses_the_layer_key_hash_without_skipping_domain_changes():
    session = detection.ProductionDetectionSession()
    normal = immutable_image()
    domains = np.ones(normal.shape[:2], dtype=np.uint16)
    with patch.object(detection, "_array_fingerprint", wraps=detection._array_fingerprint) as hash_array:
        session.key(normal, domains, domains, "config", relief_bridge_response=normal)
        session.normal_steepness(normal[:, :, :3], domains, lambda: np.ones(domains.shape))
        session.normal_flat_ground(normal, domains, "config", lambda: np.ones(domains.shape))
        normal_calls = [call for call in hash_array.call_args_list if call.args[0].shape == normal.shape]
        assert len(normal_calls) == 1
        domains[0, 0] = 2
        result, reused = session.normal_steepness(normal, domains, lambda: np.zeros(domains.shape))
        assert not reused
        assert not result.any()
