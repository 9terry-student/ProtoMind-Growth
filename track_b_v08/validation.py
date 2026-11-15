"""Preserved regression suite plus v0.8 semantic and recovery checks."""
import pytest
from track_b_v07.validation import FixtureLocation
if __name__=='__main__':
    raise SystemExit(pytest.main([
        'track_b_origin/tests','track_b_v02/tests','track_b_v03/tests','track_b_v04/tests',
        'track_b_v05/tests','track_b_v05_relation_diagnostic/tests','track_b_v06/tests',
        'track_b_v07/tests','track_b_v071/tests','track_b_v08/tests','-q',
        '--junitxml=results/v08_validation.xml'],plugins=[FixtureLocation()]))
