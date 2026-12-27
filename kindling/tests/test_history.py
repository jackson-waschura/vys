import gzip
import json
import shutil
import struct
import zipfile
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kindling.core.config import Cfg
from kindling.core.grid import make_grid
from kindling.core.names import EVENTS
from kindling.core.names import E as EFFECT
from kindling.core.state import Learn, Profile, empty_design, empty_world
from kindling.history import Recorder, Recording, ReplayDiverged, branch, names, observe, replay, resume, standin, store, verify
from kindling.history.book import Book
from kindling.history.observe import SITE_FIELDS, quantise
from kindling.history.upgrade import upgrade

CFG = Cfg(8, 256, 24, 16, 32, 4)       # 16 design slots, so they get reused
STEP, APPLY = standin.step_fn(CFG), standin.apply_fn
KW = dict(step_fn=STEP, apply_fn=APPLY)
RAISE = {"type": "raise", "cell": 40, "radius_km": 150., "amount": 900.}


def same(a, b):
    raw = lambda x: np.asarray(jax.random.key_data(x) if jnp.issubdtype(x.dtype, jax.dtypes.prng_key) else x).tobytes()
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(raw(x) == raw(y) for x, y in zip(la, lb))


def files_equal(a, b, skip=()):
    for n in ("events", "notices", "cast", "sites", "designs", "peoples"):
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


def test_land_changes_only_when_the_land_changes(run):
    d, kept = run
    R, w = Recording(d), kept[624]
    lands = R.manifest["land"]
    assert all(x["steady"] for x in lands) and lands[1]["frame"] == 16                     # the mountain raised in week 203
    for x, y in zip(lands, lands[1:]):                                                    # and later a volcano of its own
        p, q = R.land(x["frame"]), R.land(y["frame"])
        assert abs(p["height"].astype(int) - q["height"]).max() > 4 or (p["down"] != q["down"]).any()
    a, b, C = R.land(0), R.land(48), CFG.n_cells
    h, down, nbr = np.asarray(w.land.height), np.asarray(w.land.down), make_grid(CFG.n_face).nbr
    assert abs(b["height"] + b["fine"] / 256 - h).max() <= 1 / 256 and ((b["height"] + b["fine"] / 256 > 0) == (h > 0)).all()
    assert (np.where(b["down"] < 4, nbr[np.arange(C), b["down"] % 4], np.arange(C)) == down).all()
    raw = gzip.decompress((d / lands[0]["path"]).read_bytes())
    assert len(raw) == 6 * C and np.array_equal(np.frombuffer(raw, np.uint8, C, 4 * C), a["down"])


def test_rivers_carry_what_rises_above_them():
    n = 16
    g, C = make_grid(n), 6 * n * n
    h = 1000 * np.asarray(g.xyz)[:, 2] + 100.
    lowest = g.nbr[np.arange(C), h[g.nbr].argmin(1)]
    down = np.where((h > 0) & (h[lowest] < h), lowest, np.arange(C))
    w = empty_world(Cfg(n, 8, 4, 4, 4, 4), jax.random.key(1))
    w = w.replace(land=w.land.replace(height=jnp.asarray(h, jnp.float32), down=jnp.asarray(down, jnp.int32)))
    x = observe.rises(w)
    b = np.asarray(observe.bed(w, x)).astype(int)
    assert b[h > 0].min() > 0 == b[h < 0].max() and (np.diff([b, b[down]], axis=0)[0][(h > 0) & (h[down] > 0)] >= 0).all()
    # rivers of a known size, seen again from what rises in each cell: the same rivers
    flow = np.where(b > 0, .1 * 1e5 ** ((b - 1) / 254), 0)
    again = np.asarray(observe.bed(w, observe.rises(w, jnp.asarray(flow, jnp.float32)))).astype(int)
    assert abs(again - b).max() <= 2


def test_old_recordings(run, tmp_path):
    """Files and checkpoints from before drainage was recorded can be read, gone on with, and upgraded."""
    C = CFG.n_cells
    with Recorder(standin.create(CFG, 5, 60), CFG, tmp_path / "old", ckpt_every=4, **KW) as r:
        r.run(13 * 8)
    old, new = tmp_path / "old", Recording(tmp_path / "old").land(0)
    m = strict_json(old / "manifest.json")
    m["land"] = []
    for f, k in ((0, -20), (4, 20)):                       # two years with the same hills and other rivers
        wet = np.where(new["river"] > 0, new["river"].astype(int) + k, 0).clip(0, 255)
        store.write_atomic(old / f"land_{f:05d}.bin", store.pack_land(new["height"], new["plate"], wet))
        m["land"].append({"frame": f, "path": f"land_{f:05d}.bin"})
    store.write_atomic(old / "manifest.json", store.dumps(m))
    assert set(Recording(old).land(8)) == {"height", "plate", "river"}
    for _, p in store.checkpoints(old):
        with zipfile.ZipFile(p) as z:
            files = {n: z.read(n) for n in z.namelist()}
        head = json.loads(files["outline.json"])
        eye = head["tree"]["f"][1]["f"]
        eye["flow"], eye["flow_n"] = eye.pop("runoff"), eye.pop("down_ref")
        files["outline.json"] = json.dumps(head).encode()
        with zipfile.ZipFile(p, "w") as z:
            for n, b in files.items():
                z.writestr(n, b)
    assert upgrade(old, tmp_path / "new") == (2, 1)
    got = Recording(tmp_path / "new").land(8)
    assert np.array_equal(got["down"], new["down"]) and np.array_equal(got["fine"], new["fine"])
    some = (new["river"] > 30) & (new["river"] < 230)
    assert some.any() and (abs(got["river"][some] - new["river"][some].astype(int) - 9) <= 1).all()      # the mean of flows, not bytes
    with resume(old, ckpt_every=4, **KW) as r:
        r.run(13)
        r.act(RAISE)
        r.run(13)
    R = Recording(old)
    assert len(R) == 11 and R.land(10)["height"][40] > new["height"][40] + 500 and "down" in R.land(10) and len(R.land(10)["down"]) == C
    with pytest.raises(ValueError):
        upgrade(old, tmp_path / "x")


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
    dead = [e for e in ev if e["kind"] == "leader_dies" and "story" not in e]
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
        verify(tmp_path / "d", **KW)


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


# --- hostile input --------------------------------------------------------------------------------------------------

def chaos(w):
    """A week in which every table is overwritten with garbage of the right types: NaN, infinities, ids in range but
    pointing anywhere, tables that are full in one week and empty in another, rows reused by new uids."""
    t = w.step + 1
    key = jax.random.fold_in(w.key, t)
    kind = jax.random.randint(jax.random.fold_in(key, 999), (), 0, 4)       # 0 nobody at all, 1 everything in use
    out, S, Q, D = [], CFG.max_sites, CFG.max_people, CFG.max_designs
    top = {"site": S, "cell": CFG.n_cells, "leader": Q, "root": Q, "head": Q, "machine": D, "link": S, "path": CFG.n_cells,
           "parent": D, "maker": Q, "kind": len(EVENTS), "a": 60, "b": 60, "plate": 40, "down": CFG.n_cells, "part": 22, "mat": 48}
    leaves, tree = jax.tree_util.tree_flatten_with_path(w)
    for i, (path, x) in enumerate(leaves):
        k, name = jax.random.fold_in(key, i), path[-1].name
        if name in ("key", "step", "next_uid", "next_site_uid", "causes") or path[0].name in ("causes", "learn"):
            y = x
        elif x.dtype == bool:
            y = jnp.where(kind == 0, False, jnp.where(kind == 1, True, jax.random.bernoulli(k, .5, x.shape)))
        elif name == "uid":
            y = jnp.arange(x.shape[0]) + (t // 3) * x.shape[0]
        elif name == "n":
            y = jax.random.randint(k, (), 0, 17)
        elif x.dtype == jnp.uint32:
            y = jax.random.bits(k, x.shape)
        elif jnp.issubdtype(x.dtype, jnp.integer):
            y = jax.random.randint(k, x.shape, -1 if name not in ("part", "orient", "mat") else 0, top.get(name, 1000)).astype(x.dtype)
        else:
            u = jax.random.uniform(k, x.shape)
            v = jax.random.normal(k, x.shape) * 10. ** jax.random.randint(jax.random.fold_in(k, 1), x.shape, -6, 12)
            y = jnp.where(u < .05, jnp.nan, jnp.where(u < .08, jnp.inf, jnp.where(u < .1, -jnp.inf, jnp.where(u < .15, 3e38, v))))
        out.append(y)
    return jax.tree_util.tree_unflatten(tree, out).replace(step=t)


def strict_json(path):
    return json.loads(path.read_bytes(), parse_constant=lambda c: pytest.fail(f"{c} in {path.name}"))


def test_garbage_in_valid_files_out(tmp_path):
    w = empty_world(CFG, jax.random.key(8))
    kw = dict(step_fn=chaos, apply_fn=APPLY)
    with Recorder(w, CFG, tmp_path / "x", frames_per_chunk=5, ckpt_every=7, title="chaos", describe=False, **kw) as r:
        r.run(13 * 24)
    assert verify(tmp_path / "x", **kw) == 25
    m = strict_json(tmp_path / "x" / "manifest.json")
    ev, cast, sites, designs = (strict_json(tmp_path / "x" / f"{n}.json") for n in ("events", "cast", "sites", "designs"))
    assert m["bad_numbers"] > 1000 and m["events_dropped"] > 0 and {len(v) for v in m["summary"].values()} == {25}
    assert m["summary"]["sites"][0] == 0 and max(m["summary"]["sites"]) == CFG.max_sites and min(m["summary"]["sites"][1:]) == 0
    ids = {d["id"] for d in designs}
    assert len(ids) == len(designs)
    # decoded from the text of the contract alone, not with our own reader
    C, F, i = 6 * m["n_face"] ** 2, len(m["fields"]), 0
    for path in m["chunks"]:
        b, o = gzip.decompress((tmp_path / "x" / path).read_bytes()), 0
        for _ in range(min(m["frames_per_chunk"], m["n_frames"] - i)):
            o += F * C
            for names_ in ("site_fields", "person_fields"):
                n, W = struct.unpack_from("<H", b, o)[0], len(m[names_])
                rows = np.frombuffer(b, "<f4", n * W, o + 2).reshape(n, W)
                o += 2 + 4 * n * W
                assert np.isfinite(rows).all()
                if names_ == "site_fields":
                    assert {str(int(u)) for u in rows[:, 0]} <= sites.keys() and (len(rows) == m["summary"]["sites"][i])
                    assert {str(int(u)) for u in rows[:, 4:6].ravel() if u >= 0} <= cast.keys()
                else:
                    assert n <= 256 and {str(int(u)) for u in rows[:, 0]} <= cast.keys()
            i += 1
        assert o == len(b)
    assert i == 25
    for e in ev:
        assert e["site_uid"] < 0 or str(e["site_uid"]) in sites
        assert e["uid"] < 0 or str(e["uid"]) in cast


def rows_of(*sites):
    """Site rows with (uid, pop, root)."""
    r = np.zeros((len(sites), len(SITE_FIELDS)), np.float32)
    r[:, 9:] = -1
    for k, (u, pop, root) in enumerate(sites):
        r[k, :6] = u, 10 * u, pop, .2, root, root
    return r


def a_frame(book, f, events, rows, acted=False, new=()):
    """Feed one week's events by hand and close the frame."""
    step, n = 13 * f, len(events)
    o = {"step": np.array([step]), "n": np.array([n]), "new": {"id": np.array([list(new) or [-1]])},
         "who": {"i": np.full((1, 1, 4), -1), "f": np.zeros((1, 1, 9)), "live": np.zeros((1, 1), bool)}}
    for j, k in enumerate(("kind", "cell", "a", "b", "mag")):
        o[k] = np.array([[EVENTS.index(e[0]) if j == 0 else e[j] for e in events] + [0] * (16 - n)])
    book.designs.update({i: {"id": i, "name": "a thing", "site_uid": 1, "parent": [], "step": step} for i in new})
    book.notes(o, 1, acted)
    book.frame(f, 0, {"step": step, "mats": {"alive": np.zeros(48, bool)}, "founded": np.zeros(len(rows), int),
                      "deaths": np.full((4, 2), -1)}, rows, np.zeros((0, 10), np.float32))
    return book.events[-len(book.events):]


def test_stories_say_who_did_what():
    b = Book(3, CFG)
    a_frame(b, 0, [], rows_of((1, 50, 7), (2, 30, 8)))
    # `lead`: split a = the leader left, b = the one who leaves; merge a = the one joined, b = the one who joins
    a_frame(b, 1, [("split", 10, 7, 9, .5), ("merge", 20, 7, 8, .5)], rows_of((1, 50, 7), (2, 30, 7)))
    split, merge = b.events
    assert split["uid"] == 9 and split["title"] == f"{b.person(9)} breaks away" and b.peoples[7]["name"] in split["text"]
    assert merge["uid"] == 8 and merge["title"].startswith(b.person(8))
    assert "Broke away" in b.life(9) if not b.cast[9].get("stub") else b.deeds[9][0][2].startswith("broke away")
    assert 7 not in b.deeds
    # causes come first within a week, whatever the order of emission, and nobody dies twice
    a_frame(b, 2, [("quake", 10, 1, -1, .3), ("leader_dies", 10, 7, 1, .5), ("raid", 10, 8, 7, .9), ("quake", 11, -1, -1, .8)],
            rows_of((1, 50, 7), (2, 30, 8)))
    a_frame(b, 3, [("leader_dies", 10, 7, 1, .5)], rows_of((1, 50, 9)))
    kinds = [e["kind"] for e in b.events[2:]]
    assert kinds.count("leader_dies") == 1 and kinds.index("raid") < kinds.index("leader_dies")
    # an act from outside is what its own events come from, also a machine it left behind
    a_frame(b, 4, [("quake", 10, -1, -1, .3), ("god_act", 10, 8, 9, 1.)], rows_of((1, 50, 9)), {"type": "strike", "uid": 9})
    act, hit = b.events[-2:]
    assert (act["kind"], act["uid"], hit["causes"]) == ("god_act", 9, [act["id"]]) and b.person(9) in act["title"]
    a_frame(b, 5, [("god_act", 10, 16, 5, 1.)], rows_of((1, 50, 9)), {"type": "gift"}, new=[5 + CFG.max_designs])
    a_frame(b, 6, [("machine_built", 10, 5 + CFG.max_designs, 1, 1.)], rows_of((1, 50, 9)))
    assert b.events[-1]["causes"] == [b.events[-2]["id"]] and b.events[-2]["design"] == 5 + CFG.max_designs
    # a place founded and given up between two frames still has an entry
    a_frame(b, 7, [("site_founded", 77, 6, -1, .2), ("site_abandoned", 77, 6, -1, .2)], rows_of((1, 50, 9)))
    assert b.sites[6]["cell"] == 77 and b.sites[6]["ended_step"] == 91


def a_machine(i, temp=20., **effects):
    eff = np.zeros((8, 8), np.float32)
    for k, v in effects.items():
        eff[:, EFFECT[k]] = v
    z = np.zeros(8, np.float32)
    prof = Profile(effect=eff, temp=np.broadcast_to(np.float32(temp), 8), fuel=z + 9, crew=np.float32(0), mass=np.zeros(48, np.float32), life=np.float32(99), burst=np.float32(0),
                   power=z, omega=np.zeros((6, 5, 4), np.float32), ok=True)
    return dict(id=i, prof=prof, design=jax.tree.map(np.asarray, empty_design()), maker_uid=-1, step=5, site_uid=1, parent=np.array([-1, -1]))


def test_only_what_melts_something_is_a_furnace():
    b = Book(3, CFG)
    b.add_design(a_machine(1, 700., smelt=50., lift=1.))
    b.add_design(a_machine(2, 701., smelt=50., lift=1.))
    b.add_design(a_machine(3, 300., smelt=50.))
    # as hot as a furnace in a gale only, where it melts little: the rest of the year it lifts water
    b.add_design(a_machine(4, [20.] * 7 + [900.], smelt=[50.] * 7 + [.1], lift=1.))
    assert [b.designs[i]["what"] for i in (1, 2, 3, 4)] == ["fire water lifter", "fire furnace", "fire contraption", "fire water lifter"]
    assert "smelted" not in b.designs[1]["text"] and "50.0 t smelted" in b.designs[2]["text"] and b.designs[1]["effect"][0][EFFECT["smelt"]] == 50


def test_lukewarm_hearths_do_not_count_as_smelters_in_a_frame():
    """The power shown, and what a machine is kept for, go by what the economy lets it do."""
    import test_economy as T
    from kindling.history.ways import WAYS, ways
    w = T.yards(T.designs(T.world(), d10=dict(smelt=50., haul=.5, temp=500.)), [10, T.FURNACE], [2., 1.])
    w = T.edit(w, want=T.wish(smelt=5., haul=5.), stock=w.sites.stock.at[:, T.HARD].set(50.))
    w = w.replace(lib=w.lib.replace(prof=w.lib.prof.replace(power=w.lib.prof.power * 0 + 1000.)),
                  sites=w.sites.replace(output=(w.sites.output * 0).at[:, EFFECT["smelt"]].set(1.)))
    np.testing.assert_allclose(observe.site_power(w)[0], 1., rtol=1e-3)           # the furnace does all it can, the hearths nothing
    use = np.asarray(ways(w, T.CFG, T.G))[0, [WAYS.index("u0"), WAYS.index("u1")]]
    assert use[0] != EFFECT["smelt"] == use[1]


def namesakes(make, folk, seed, n=4000):
    """Two uids whose first names are the same."""
    seen = {}
    for u in range(n):
        v = seen.setdefault(make(u, folk, seed), u)
        if v != u:
            return v, u
    raise AssertionError("no two alike")


def test_no_two_living_places_share_a_name():
    b = Book(3, CFG)
    u, v = namesakes(names.site, .2, 3)
    b.add_site(u, 10, 0, .2)
    b.add_site(v, 20, 5, .2)
    assert b.site(u) == names.site(u, .2, 3) != b.site(v) and b.site(v) == names.site(v, .2, 3, 1)
    b = Book(3, CFG)
    b.add_site(u, 10, 0, .2)
    b.sites[u]["ended_step"] = 4
    b.add_site(v, 20, 5, .2)
    assert b.site(v) == names.site(v, .2, 3)                    # nobody lives at the first any more


def test_no_two_peoples_ever_share_a_name():
    b = Book(3, CFG)
    u, v = namesakes(names.people, float(np.float32(.2)), 3)
    a_frame(b, 0, [], rows_of((1, 50, u)))
    a_frame(b, 1, [], rows_of((2, 50, v)))
    assert b.peoples[u]["ended_step"] == 13 and b.peoples[u]["name"] == names.people(u, float(np.float32(.2)), 3) != b.peoples[v]["name"]


def test_the_nearest_place_was_there_already():
    b = Book(3, CFG)
    b.add_site(1, 0, 0, .2)
    b.add_site(2, 100, 20, .2)
    b.present = {1, 2}
    a_frame(b, 1, [("flood", 100, -1, -1, .5)], rows_of((1, 50, 7), (2, 30, 7)))
    assert b.site(1) in b.events[-1]["title"]                  # week 13
    assert b.site(1) in b._near(100, 19) and b.site(2) in b._near(100, 20)
    assert b._near(100, -1) == "in the wilds"


def test_a_recording_told_again_gives_namesakes_names_of_their_own(run, tmp_path):
    from kindling import watcher
    from kindling.watcher import again
    a, d = tmp_path / "a", tmp_path / "b"
    shutil.copytree(run[0], a)
    s = store.read_json(a / "sites.json")
    x, y = sorted((u for u in s if s[u]["ended_step"] is None), key=lambda u: s[u]["founded_step"])[:2]
    s[y]["name"] = s[x]["name"]
    store.write_atomic(a / "sites.json", store.dumps(s))
    again.write(watcher.retell(a), a, d)
    t = store.read_json(d / "sites.json")
    assert t[x] == s[x] and t[y]["name"] != s[x]["name"] and {k: v for k, v in t.items() if k != y} == {k: v for k, v in s.items() if k != y}
    assert {**t[y], "name": ""} == {**s[y], "name": ""}
    for p in (p for p in a.rglob("*") if p.suffix in (".bin", ".zip", ".npz", ".gz")):
        assert p.read_bytes() == (d / p.relative_to(a)).read_bytes()
    assert store.read_json(d / "peoples.json") == store.read_json(a / "peoples.json")          # these had names of their own


def test_foreign_words_cannot_spoil_the_files(tmp_path):
    answers = iter([{"title": np.str_("T"), "score": np.float32(.5), "causes": np.array([0, 99])}, {"score": "high"}, 7,
                    {"score": np.nan, "causes": [None]}, ("t", "x", np.float64(2))])
    b = Book(3, CFG, describe=lambda e, book: next(answers))
    for f in range(5):
        a_frame(b, f, [("fire", 10, -1, -1, .5)], rows_of((1, 50, 7)))
    b.write(tmp_path)
    ev = strict_json(tmp_path / "events.json")
    assert [e["score"] for e in ev][0::4] == [.5, 1.] and ev[0]["title"] == "T" and all(e["title"] and e["text"] for e in ev)
    # numbers in order in the file, however many are added at once
    b.describe = None
    for f in range(5, 60):
        a_frame(b, f, [("fire", 10, -1, -1, .5)], rows_of((1, 50, 7)))
        if f == 28:
            b.write(tmp_path)
    b.write(tmp_path)
    assert [e["id"] for e in strict_json(tmp_path / "events.json")] == list(range(60))


def test_awkward_actions(tmp_path):
    d = tmp_path / "a"
    r = Recorder(standin.create(CFG, 2, 60), CFG, d, ckpt_every=4, publish_s=0, **KW)
    mine = {"type": "raise", "cell": np.int64(40), "radius_km": np.float32(150.1), "amount": jnp.float32(700.3)}
    r.act(mine)
    r.checkpoint()                                       # must not take the place of the world before the action
    mine["amount"] = 1.                                  # the caller's own business now
    r.schedule(20, {"type": "nonsense"})
    r.schedule(20, RAISE)
    with pytest.raises(ValueError, match="unknown action"):
        r.run(30)
    assert r.step == 20 and r.applied == len(r.actions) == 2      # the good one of the same week still happened
    for bad in ("quake", {"type": "raise", "amount": float("nan")}):
        with pytest.raises(ValueError):
            r.act(bad)
    r.run(32)
    w = r.world
    # branches and replays from a recording that is still being made
    with pytest.raises(ValueError, match="unknown action"):
        branch(d, 30, {"type": "nonsense"}, tmp_path / "b", **KW)
    assert not (tmp_path / "b").exists()
    r.flush()
    assert same(replay(d, 52, **KW), w)
    r.close()
    assert verify(d, **KW) == 5 and Recording(d).actions[0]["action"]["amount"] == float(np.float32(700.3))


def test_checkpoints_fit_their_budget(tmp_path):
    with Recorder(standin.create(CFG, 2, 60), CFG, tmp_path / "a", ckpt_every=1, ckpt_gb=0, **KW) as r:
        r.run(13 * 9)
        kept = r.world
    left = [s for s, _ in store.checkpoints(tmp_path / "a")]
    assert left == [0, 104, 117] and same(replay(tmp_path / "a", 117, **KW), kept) and verify(tmp_path / "a", **KW) == 10
