"""Full preserved regression suite plus v0.7.1 audit/correction tests."""
import pytest
from track_b_v07.validation import FixtureLocation

if __name__=='__main__':
    raise SystemExit(pytest.main([
        'track_b_origin/tests','track_b_v02/tests','track_b_v03/tests','track_b_v04/tests',
        'track_b_v05/tests','track_b_v05_relation_diagnostic/tests','track_b_v06/tests',
        'track_b_v07/tests','track_b_v071/tests','-q',
        '--junitxml=results/v071_validation.xml'],plugins=[FixtureLocation()]))
