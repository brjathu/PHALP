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


def _make_stub_module(mod_name):
    mod = types.ModuleType(mod_name)
    mod.__spec__ = importlib.machinery.ModuleSpec(mod_name, None)
    return mod


def _ensure_optional_deps_for_test():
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

    try:
        importlib.import_module("cv2")
    except (ImportError, AttributeError):
        sys.modules["cv2"] = _make_stub_module("cv2")

    try:
        importlib.import_module("scipy.stats")
    except (ImportError, AttributeError):
        scipy_mod = _make_stub_module("scipy")
        scipy_stats = _make_stub_module("scipy.stats")
        scipy_mod.stats = scipy_stats
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.stats"] = scipy_stats

    try:
        importlib.import_module("dill")
    except (ImportError, AttributeError):
        sys.modules["dill"] = _make_stub_module("dill")

    try:
        importlib.import_module("rich.logging")
        importlib.import_module("rich.progress")
    except (ImportError, AttributeError):
        rich_mod = _make_stub_module("rich")
        rich_logging = _make_stub_module("rich.logging")
        rich_logging.RichHandler = object
        rich_progress = _make_stub_module("rich.progress")
        for attr in (
            "BarColumn",
            "Progress",
            "SpinnerColumn",
            "TaskProgressColumn",
            "TextColumn",
            "TimeElapsedColumn",
            "TimeRemainingColumn",
            "TransferSpeedColumn",
        ):
            setattr(rich_progress, attr, object)
        rich_mod.logging = rich_logging
        rich_mod.progress = rich_progress
        sys.modules["rich"] = rich_mod
        sys.modules["rich.logging"] = rich_logging
        sys.modules["rich.progress"] = rich_progress


_ensure_optional_deps_for_test()
joblib = importlib.import_module("joblib")
torch = importlib.import_module("torch")
postprocessor_mod = importlib.import_module("phalp.visualize.postprocessor")
Postprocessor = postprocessor_mod.Postprocessor


class _FakeCamTensor:
    def __init__(self, values):
        self._values = values

    def __getitem__(self, _idx):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _FakeAvaTensor:
    def cpu(self):
        return self


def _build_postprocessor(tmp_path, smoothed_track):
    cfg = SimpleNamespace(
        post_process=SimpleNamespace(apply_smoothing=True),
        video=SimpleNamespace(output_dir=str(tmp_path)),
    )
    pose_predictor = SimpleNamespace(
        smooth_tracks=lambda fast_track, moving_window=True, step=32, window=32: (
            smoothed_track
        )
    )
    phalp_tracker = SimpleNamespace(pose_predictor=pose_predictor)
    return Postprocessor(cfg, phalp_tracker)


def _patch_postprocessor_helpers(monkeypatch, tid=1, frame_name="frame_0001.jpg"):
    monkeypatch.setattr(
        postprocessor_mod,
        "get_tracks",
        lambda visuals: {tid: {frame_name: {"frame_name": frame_name}}},
    )
    monkeypatch.setattr(
        postprocessor_mod,
        "create_fast_tracklets",
        lambda track: {"frame_name": [frame_name]},
    )
    monkeypatch.setattr(
        postprocessor_mod,
        "pose_camera_vector_to_smpl",
        lambda vec: (
            {"global_orient": [[1.0]], "body_pose": [[1.0]], "betas": [0.0]},
            [0.0, 0.0, 1.0],
        ),
    )
    monkeypatch.setattr(
        postprocessor_mod,
        "to_ava_labels",
        lambda ava, cfg: (["100% : stand"], {}),
    )
    if not torch.cuda.is_available():
        try:
            torch.zeros(1).numpy()
        except (RuntimeError, TypeError, AttributeError):
            monkeypatch.setattr(
                torch.Tensor, "numpy", lambda self: _FakeArray(self.tolist())
            )


def test_post_process_save_fast_tracks_without_apperance_index(
    tmp_path, monkeypatch
):
    frame_name = "frame_0001.jpg"
    tid = 1
    _patch_postprocessor_helpers(monkeypatch, tid=tid, frame_name=frame_name)

    smoothed_track = {
        "frame_name": [frame_name],
        "pose_shape": torch.zeros(1, 1, 229),
        "cam_smoothed": [_FakeCamTensor([0.1, 0.2, 0.3])],
        "ava_action": [_FakeAvaTensor()],
    }
    postprocessor = _build_postprocessor(tmp_path, smoothed_track)
    assert not (tmp_path / "results_temporal_fast").exists()

    final_visuals_dic = {
        frame_name: {
            "tid": [tid],
            "tracked_time": [0],
            "camera": [[0.0, 0.0, 1.0]],
            "smpl": [{}],
        }
    }

    result = postprocessor.post_process(
        final_visuals_dic, save_fast_tracks=True, video_pkl_name="demo"
    )

    saved_pkl = tmp_path / "results_temporal_fast" / "demo_1_1.pkl"
    assert saved_pkl.exists()
    loaded = joblib.load(saved_pkl)
    assert loaded["apperance_dict"] == {}
    assert loaded["action_label_psudo"] == {}
    assert result[frame_name]["label"][tid] == ["100% : stand"]


def test_post_process_save_fast_tracks_with_apperance_fields(
    tmp_path, monkeypatch
):
    frame_name = "frame_0001.jpg"
    tid = 1
    _patch_postprocessor_helpers(monkeypatch, tid=tid, frame_name=frame_name)

    smoothed_track = {
        "frame_name": [frame_name],
        "pose_shape": torch.zeros(1, 1, 229),
        "cam_smoothed": [_FakeCamTensor([0.1, 0.2, 0.3])],
        "ava_action": [_FakeAvaTensor()],
        "apperance_index": [{(0, 0): 7}],
        "apperance_emb": ["feat_0"],
        "action_emb": ["act_0"],
    }
    postprocessor = _build_postprocessor(tmp_path, smoothed_track)

    final_visuals_dic = {
        frame_name: {
            "tid": [tid],
            "tracked_time": [2],
            "camera": [[0.0, 0.0, 1.0]],
            "smpl": [{}],
        }
    }

    result = postprocessor.post_process(
        final_visuals_dic, save_fast_tracks=True, video_pkl_name="demo"
    )

    saved_pkl = tmp_path / "results_temporal_fast" / "demo_1_1.pkl"
    assert saved_pkl.exists()
    loaded = joblib.load(saved_pkl)
    assert loaded["apperance_dict"] == {7: "feat_0"}
    assert loaded["action_label_psudo"] == {7: "act_0"}
    assert result[frame_name]["tracked_time"] == [-1]
