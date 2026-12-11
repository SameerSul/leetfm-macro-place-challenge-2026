"""Regression for macro names that collide when converted to Bookshelf."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dreamplace_bridge import run_bridge as bridge
from dreamplace_bridge.bookshelf_to_pb import read_dreamplace_positions
from dreamplace_bridge.pb_to_bookshelf import convert


def test_name_collision_roundtrip_and_progress(tmp_path, monkeypatch):
    def node(name, x):
        return SimpleNamespace(get_name=lambda: name, get_pos=lambda: (x, 20.0),
                               get_width=lambda: 2.0, get_height=lambda: 2.0)

    plc = SimpleNamespace(
        hard_macro_indices=[0, 1], soft_macro_indices=[2], port_indices=[],
        modules_w_pins=[node("bank[0]", 10), node("bank_0_", 30), node("bank<0>", 50)],
        get_canvas_width_height=lambda: (100, 100), nets={},
    )
    inputs = tmp_path / "chip"
    inputs.mkdir()
    (inputs / "netlist.pb.txt").touch()
    files = tmp_path / "bookshelf"
    convert(inputs, files, plc=plc, soft_macros_movable=True)
    names_path = files / "chip.names.json"
    assert json.loads(names_path.read_text()) == {
        "bank[0]": "bank_0_", "bank_0_": "bank_0__1", "bank<0>": "bank_0__2"
    }
    # Raw identities survive a different enumeration order on readback.
    plc.hard_macro_indices.reverse()
    pl = files / "chip.pl"
    hard = read_dreamplace_positions(plc, files, "chip", pl)
    np.testing.assert_array_equal(hard, [[30, 20], [10, 20]])
    # Old exports without a name sidecar use the original export order.
    plc.hard_macro_indices.reverse()
    names_path.unlink()
    hard = read_dreamplace_positions(plc, files, "chip", pl)
    np.testing.assert_array_equal(hard, [[10, 20], [30, 20]])

    # Stand in only for the native solver: distinguish its output from the seed.
    lower_left = np.array([[11000, 21000], [31000, 41000], [51000, 61000]], dtype=np.float32)
    record = {"iteration": 10, "dtype": "float32", "count": 3,
              "coordinates": base64.b64encode(lower_left.tobytes()).decode()}
    solver = tmp_path / "solver.py"
    solver.write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "cfg = json.loads(Path(sys.argv[1]).read_text())\n"
        "out = Path(cfg['result_dir']) / 'chip' / 'chip.gp.pl'\n"
        "out.parent.mkdir(parents=True)\n"
        "out.write_text('UCLA pl 1.0\\nbank_0_ 11000 21000 : N\\n"
        "bank_0__1 31000 41000 : N\\nbank_0__2 51000 61000 : N\\n')\n"
        f"print({'VIVAPLACE_PROGRESS ' + json.dumps(record)!r})\n"
    )
    monkeypatch.setattr(bridge, "is_available", lambda: True)
    monkeypatch.setattr(bridge, "VENV_PYTHON", Path(sys.executable))
    monkeypatch.setattr(bridge, "DREAMPLACE_PLACER", solver)
    monkeypatch.setattr(bridge, "DREAMPLACE_INSTALL", tmp_path)
    events = []
    hard, soft = bridge.run_dreamplace(str(inputs), plc, scratch_root=str(tmp_path / "scratch"),
                                       soft_macros_movable=True, return_full=True,
                                       event_sink=events.append)
    expected = [[12, 22], [32, 42], [52, 62]]
    np.testing.assert_array_equal(np.vstack((hard, soft)), expected)
    assert [event["indices"] for event in events] == [[0, 1, 2]]
    np.testing.assert_array_equal(events[0]["new_positions"], expected)
