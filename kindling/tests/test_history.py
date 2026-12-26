import json
import shutil
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling.core.config import Cfg
from kindling.core.names import EVENTS
from kindling.core.state import Learn, empty_world
from kindling.history import Recorder, Recording, ReplayDiverged, branch, names, replay, resume, standin, store, verify
from kindling.history.observe import FIELDS, quantise

CFG = Cfg(8, 256, 24, 16, 32, 4)       # 16 design slots, so they get reused
STEP, APPLY = standin.step_fn(CFG), standin.apply_fn
KW = dict(step_fn=STEP, apply_fn=APPLY)
RAISE = {"type": "raise", "cell": 40, "radius_km": 150., "amount": 900.}


def same(a, b):
    raw = lambda x: np.asarray(jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x).tobytes()
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(raw(x) == raw(y) for x, y in zip(la, lb))


def files_equal(a, b, skip=()):
    for n in ("events", "cast", "sites", "designs", "peoples"):
        x, y = (json.loads((d / f"{n}.json").read_bytes()) for d in (a, b))
        assert x == y, n
    A, B = Recording(a), Recording(b)
    assert len(A) == len(B)
    for i in range(len(A)):
        for f in ("bytes", "sites", "cast"):
            assert np.array_equal(getattr(A.frame(i), f), getattr(B.frame(i), f)), (i, f)
        for k, v in A.land(i).items():
            assert np.array_equal(v, B.land(i)[k])
    drop = lambda m: {k: v for k, v in m.items() if k != "branch"}
    assert drop(A.manifest) == drop(B.manifest)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Twelve years, with a mountain raised in the middle of a season and the leader of the first site struck down."""
    d = tmp_path_factory.mktemp("h") / "a"
    kept = {}
    rec = Recorder(standin.create(CFG, 5, 120), CFG, d, frames_per_chunk=6, ckpt_every=8, **KW)
    for upto in (100, 203, 307, 624):
        rec.run(upto - rec.step)
        if upto == 203:
            rec.act(RAISE)
        if upto == 307:
            w = rec.world
            rec.act({"type": "strike", "uid": int(w.ppl.uid[w.sites.head[int(jnp.argmax(w.sites.alive))]])})
        kept[upto] = jax.tree.map(lambda x: x.copy(), rec.world)
    rec.close()
    return d, kept


def test_names():
    a = [names.person(i, .3, 9) for i in range(300)]
    assert a == [names.person(i, .3, 9) for i in range(300)] and len(set(a)) > 280
    assert names.person(4, .1, 9) != names.person(4, .1, 10)
    # nearness of sound: letters-pair profiles of close folk are closer than those of far folk
    def sound(f):
        v = np.zeros((27, 27))
        for i in range(400):
            s = names.person(i + int(f * 1e4), f, 9).lower()
            for x, y in zip(s, s[1:]):
                v[ord(x) - 97, ord(y) - 97] += 1
        return v / np.linalg.norm(v)
    home, near, far = sound(.3), sound(.31), [sound(f) for f in (.55, .8, .05)]
    assert (home * near).sum() > .8 > .6 > max((home * f).sum() for f in far)
    for f in (names.site, names.people):
        assert f(3, .5, 1) == f(3, .5, 1)
    assert names.people(3).startswith("the ")


def test_quantise():
    x = jnp.array([0., 1e-3, .0123, 5., 900., 1e9, jnp.nan])
    b = np.asarray(quantise(x, 1e-3, 1e3, True))
    v = np.where(b == 0, 0, 1e-3 * 1e6 ** (b / 255))
    assert b[0] == 0 and b[1] >= 1 and b[5] == 255 and b[6] == 0 and np.allclose(v[1:5], x[1:5], rtol=.06)


def test_frames_show_the_world(run):
    d, kept = run
    R, w = Recording(d), kept[624]
    assert len(R) == 49 and R.step(48) == 624
    f = R.frame(48)
    assert abs(f.field("temp") - np.asarray(w.sky.temp)).max() <= 160 / 255 / 2 + 1e-3
    assert abs(f.field("forest") - np.asarray(w.life.forest)).max() < .003
    alive = np.asarray(w.sites.alive)
    assert f.site("uid").tolist() == np.asarray(w.sites.uid)[alive].tolist()
    assert f.site("pop").sum() == np.asarray(w.ppl.alive).sum() == R.manifest["summary"]["pop"][48]
    heads = {int(u) for u in f.site("head_uid")}
    cast = [int(u) for u in f.person("uid")]
    assert len(set(cast)) == len(cast) and set(cast[:len(heads)]) == heads
    living = set(np.asarray(w.ppl.uid)[np.asarray(w.ppl.alive)].tolist())
    assert set(cast) <= living
    assert abs(R.land(48)["height"] - np.asarray(w.land.height)).max() <= 21
    assert R.land(48)["river"].max() > 0
    # nobody is mentioned without an entry
    for i in range(len(R)):
        f = R.frame(i)
        for k in ("root_uid", "head_uid"):
            assert {int(u) for u in f.site(k)} - {-1} <= R.cast.keys()
        assert {int(u) for u in f.site("uid")} <= R.sites.keys() and {int(u) for u in f.person("uid")} <= R.cast.keys()
        s = f.sites
        for k in range(6):
            assert set(s[:, 9 + 2 * k].astype(int)) - {-1} <= R.designs.keys()


def test_events_and_lives(run):
    d, kept = run
    R = Recording(d)
    ev = R.events
    assert [e["id"] for e in ev] == list(range(len(ev))) and [e["step"] for e in ev] == sorted(e["step"] for e in ev)
    assert all(e["kind"] in EVENTS and e["title"] and 0 <= e["score"] <= 1 and all(c < e["id"] for c in e["causes"]) for e in ev)
    assert all(0 <= e["frame"] < len(R) for e in ev)
    made = [e for e in ev if e["kind"] == "invention"]
    assert len(made) == len({e["design"] for e in made}) > 16      # more designs than slots, each with its own id
    for e in made:
        x = R.designs[e["design"]]
        assert (x["step"], x["maker_uid"]) == (e["step"], e["uid"]) and len(x["part"]) == 120
    dead = [e for e in ev if e["kind"] == "leader_dies"]
    assert dead and all(R.cast[e["uid"]]["died_step"] == e["step"] for e in dead)
    gone = {u for u, c in R.cast.items() if c["died_step"] is not None}
    w = kept[624]
    assert not gone & set(np.asarray(w.ppl.uid)[np.asarray(w.ppl.alive)].tolist())
    assert {e["step"] for e in ev if e["kind"] == "god_act"} == {203, 307}
    assert len(R.peoples) >= 2 and R.manifest["bad_numbers"] == 0


def test_replay_is_exact(run):
    d, kept = run
    for step, w in kept.items():
        assert same(replay(d, step, **KW), w), step
    assert not same(replay(d, 203, actions_at_step=False, **KW), kept[203])
    assert verify(d, **KW) == 49


def test_replay_notices_a_different_past(run, tmp_path):
    shutil.copytree(run[0], tmp_path / "d")
    log = json.loads((tmp_path / "d" / "actions.json").read_bytes())
    log[0]["action"]["amount"] += .01
    (tmp_path / "d" / "actions.json").write_text(json.dumps(log))
    with pytest.raises(ReplayDiverged):
        replay(tmp_path / "d", 211, **KW)


def test_branch(run, tmp_path):
    d, kept = run
    before = {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}
    hit = branch(d, 260, {"type": "raise", "cell": 90, "radius_km": 200., "amount": 3000.}, tmp_path / "b", publish_s=0, **KW)
    assert hit.step == 260
    hit.run(624 - 260)
    hit.close()
    A, B = Recording(d), Recording(tmp_path / "b")
    assert len(B) == len(A) and [a["step"] for a in B.actions] == [203, 260]
    assert all(np.array_equal(A.frame(i).bytes, B.frame(i).bytes) for i in range(21))
    assert not np.array_equal(A.frame(21).bytes, B.frame(21).bytes)
    assert B.land(21)["height"][90] > A.land(21)["height"][90] + 2000
    assert B.manifest["branch"]["step"] == 260 and verify(tmp_path / "b", **KW) == 49
    assert before == {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}


def test_resume_equals_never_stopping(run, tmp_path):
    d, _ = run
    # cut back to an earlier frame by branching with nothing, stop mid-season, resume, repeat the second action
    r = branch(d, 13 * 20, None, tmp_path / "c", ckpt_every=8, **KW)
    r.run(30)
    r.close()
    r = resume(tmp_path / "c", ckpt_every=8, **KW)
    assert r.step == 13 * 22
    second = Recording(d).actions[1]
    r.schedule(second["step"], second["action"])
    r.run(624 - r.step)
    r.close()
    files_equal(d, tmp_path / "c")


def test_growing_recording_can_be_followed(tmp_path):
    seen = []

    def look(n):
        R = Recording(tmp_path / "g")
        assert len(R) == n == len(R.manifest["summary"]["pop"])
        f = R.frame(n - 1)
        assert {int(u) for u in f.person("uid")} <= R.cast.keys() and all(e["frame"] < n for e in R.events)
        seen.append(n)
    with Recorder(standin.create(CFG, 6, 60), CFG, tmp_path / "g", frames_per_chunk=4, publish_s=0, on_frame=look, **KW) as r:
        r.run(13 * 10)
        with pytest.raises(ValueError):
            r.act({"type": "nonsense"})
        assert r.actions == []
        r.run(5)
    assert seen[-1] == 11 and len(seen) > 5
    with pytest.raises(FileExistsError):
        Recorder(standin.create(CFG, 6, 60), CFG, tmp_path / "g", **KW)


def test_checkpoint_files(tmp_path):
    w = empty_world(CFG, jax.random.key(3)).replace(learn=Learn({"net": [jnp.ones(3), (jnp.zeros(2), None)]}, {"n": jnp.int32(4)}))
    store.save_tree(tmp_path / "x.npz", w, step=1)
    v, meta = store.load_tree(tmp_path / "x.npz")
    assert same(v, w) and jax.tree.structure(v) == jax.tree.structure(w) and meta == {"step": 1}
    (tmp_path / "ckpt").mkdir()
    for s in range(0, 4000, 100):
        shutil.copy(tmp_path / "x.npz", tmp_path / "ckpt" / f"{s:09d}.npz")
        store.thin(tmp_path, 12)
    left = [s for s, _ in store.checkpoints(tmp_path)]
    assert len(left) == 12 and left[0] == 0 and left[-2:] == [3800, 3900] and max(np.diff(left)) <= 900
