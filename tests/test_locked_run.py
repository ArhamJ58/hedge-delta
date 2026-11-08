"""The locked run must be reproducible from code: SP and H-matched rebuilt here equal outputs/run.pkl."""
import pickle
from pathlib import Path

import pandas as pd
import pytest

from hedge_delta import strategies as st
from hedge_delta.engine import run

RUN = Path(__file__).resolve().parents[1] / "outputs" / "run.pkl"


@pytest.mark.skipif(not RUN.exists(), reason="needs outputs/run.pkl from the real run")
def test_locked_frames_identical():
    with open(RUN, "rb") as fh:
        out = pickle.load(fh)
    mk = out["market"]
    params = st.SyntheticPutParams(kappa=out["kappa"])
    sp = run(mk, st.synthetic_put(mk, out["vols"]["har"], params), "SP").frame
    pd.testing.assert_frame_equal(sp, out["frames"]["SP"])
    hm = run(mk, st.constant(out["h_matched"]), "H-matched").frame
    pd.testing.assert_frame_equal(hm, out["frames"]["H-matched"])
