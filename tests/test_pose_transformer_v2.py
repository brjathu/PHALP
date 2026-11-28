import importlib
import importlib.machinery
import sys
import types
from types import SimpleNamespace


class _FakeArray(list):
    def astype(self, _dtype):
        return self

    def __eq__(self, other):
        return [x == other for x in self]

    @property
    def shape(self):
        if self and isinstance(self[0], list):
            return (len(self), len(self[0]))
        return (len(self),)


def _ensure_numpy_for_torch():
    try:
        np = importlib.import_module("numpy")
        has_real_numpy = hasattr(np, "ndarray") and not hasattr(
            np, "_phalp_test_stub"
        )
    except ImportError:
        has_real_numpy = False

    if not has_real_numpy:

        class _FakeNumPy(types.ModuleType):
            def __getattr__(self, name):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                if name == "zeros":
                    return lambda shape, *_a, **_kw: _FakeArray(
                        [0] * (shape[0] if isinstance(shape, tuple) else shape)
                    )
                if name == "array":
                    return lambda obj, *_a, **_kw: (
                        obj if isinstance(obj, _FakeArray) else _FakeArray(obj)
                    )
                if name == "where":
                    return lambda cond: ([i for i, v in enumerate(cond) if v],)
                return lambda *_args, **_kwargs: None

        fake_np = _FakeNumPy("numpy")
        fake_np.__spec__ = importlib.machinery.ModuleSpec("numpy", None)
        fake_np._phalp_test_stub = True
        fake_np.ndarray = type("ndarray", (), {})
        fake_np.generic = type("generic", (), {})
        fake_np.number = type("number", (), {})
        fake_np.bool_ = bool
        fake_np.object_ = object
        fake_np.float32 = float
        fake_np.float64 = float
        fake_np.int64 = int
        sys.modules["numpy"] = fake_np


_ensure_numpy_for_torch()
torch = importlib.import_module("torch")
Pose_transformer_v2 = importlib.import_module(
    "phalp.models.predictor.pose_transformer_v2"
).Pose_transformer_v2


def _make_predictor(frame_length=8):
    predictor = Pose_transformer_v2.__new__(Pose_transformer_v2)
    torch.nn.Module.__init__(predictor)
    predictor.cfg = SimpleNamespace(
        frame_length=frame_length,
        max_people=1,
        mask_type_test="zero",
    )
    predictor.mean_ = torch.zeros(1, frame_length, 229)
    predictor.std_ = torch.ones(1, frame_length, 229)
    predictor.encoder = lambda input_data, mask_type: (
        torch.zeros(1, 1 + frame_length, 16),
        0,
    )
    predictor.readout_pose = lambda tokens: {
        "pose_camera": torch.arange(frame_length, dtype=torch.float32)
        .view(1, frame_length, 1, 1)
        .expand(1, frame_length, 1, 229)
        .clone()
    }
    return predictor


def test_predict_next_clamped_time_handles_python_int(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)

    predictor = _make_predictor(frame_length=8)
    en_pose = torch.ones(1, 3, 229)
    en_data = torch.zeros(1, 3, 6)
    en_time = torch.tensor([[0, 2, 12]], dtype=torch.long)
    time_to_predict = torch.tensor([0], dtype=torch.long)

    out = predictor.predict_next(en_pose, en_data, en_time, time_to_predict)

    assert out.shape == (1, 229)
    assert torch.all(out == 7.0)


def test_predict_next_in_range_and_boundary_time_handles_tensor(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)

    predictor = _make_predictor(frame_length=8)
    en_pose = torch.ones(1, 3, 229)
    en_data = torch.zeros(1, 3, 6)
    en_time = torch.tensor([[5, 6, 8]], dtype=torch.long)
    time_to_predict = torch.tensor([0], dtype=torch.long)

    out = predictor.predict_next(en_pose, en_data, en_time, time_to_predict)

    assert out.shape == (1, 229)
    assert torch.all(out == 3.0)

    boundary_time = torch.tensor([[1, 4, 8]], dtype=torch.long)
    boundary_out = predictor.predict_next(
        en_pose, en_data, boundary_time, time_to_predict
    )

    assert boundary_out.shape == (1, 229)
    assert torch.all(boundary_out == 7.0)
