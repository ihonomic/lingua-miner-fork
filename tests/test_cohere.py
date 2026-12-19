"""Cohere Transcribe 2 como modelo opcional (app/transcribe.py)."""
from fastapi.testclient import TestClient

import app.main as main
from app import transcribe as T


def _w(w, start, end):
    return {"w": w, "start": start, "end": end}


def test_segments_cut_at_sentence_end():
    segs = T.segments_from_words([
        _w("Und", 0.0, 0.2), _w("bleib", 0.2, 0.5), _w("hier.", 0.5, 0.9),
        _w("Klar,", 1.0, 1.3), _w("gerne!", 1.3, 1.7),
    ])
    assert [s["text"] for s in segs] == ["Und bleib hier.", "Klar, gerne!"]
    assert (segs[0]["start"], segs[0]["end"]) == (0.0, 0.9)
    assert segs[1]["words"][0]["w"] == "Klar,"
    assert segs[0]["logprob"] == 0.0 and segs[0]["tokens"]


def test_segments_cut_at_long_pause_and_max_length():
    words = [_w("eins", 0.0, 0.3), _w("zwei", 3.0, 3.3)]          # 2,7 s de pausa
    assert len(T.segments_from_words(words)) == 2
    long = [_w(f"w{i}", i * 1.0, i * 1.0 + 0.8) for i in range(40)]  # 40 s sin punto
    assert all(s["end"] - s["start"] <= 15.0 for s in T.segments_from_words(long))


def test_segments_without_spaces_for_chinese():
    segs = T.segments_from_words([_w("你好", 0.0, 0.4), _w("。", 0.4, 0.5)], no_space=True)
    assert segs[0]["text"] == "你好。"


def test_cohere_offered_only_for_its_languages(monkeypatch):
    monkeypatch.setattr(T, "cohere_installed", lambda: True)
    assert T.COHERE_KEY in T.available_models("de")
    assert T.COHERE_KEY not in T.available_models("ca")      # Cohere no tiene catalán
    assert T.COHERE_KEY not in T.available_models("ru")
    monkeypatch.setattr(T, "cohere_installed", lambda: False)
    assert T.COHERE_KEY not in T.available_models("de")      # sin el extra, no se ofrece


def test_transcribe_dispatches_to_cohere(monkeypatch):
    seen = {}
    monkeypatch.setattr(T, "_transcribe_cohere",
                        lambda jid, path, code: seen.update(path=path) or [])
    T.transcribe("job", "/x.mp4", T.COHERE_KEY, 60.0)
    assert seen["path"] == "/x.mp4"


def test_api_rejects_cohere_when_not_installed(tmp_path, monkeypatch):
    main.CON = main.db.connect(tmp_path / "t.db")
    c = TestClient(main.app)
    sid = main.db.create_session(main.CON, title="x", source_type="upload",
                                 media_path="/nope.mp4", srt_source="none",
                                 model_size="-", duration_secs=0,
                                 transcript_json="[]")
    c.post("/api/settings", json={"language": "de"})
    try:
        monkeypatch.setattr(T, "cohere_installed", lambda: False)
        r = c.post(f"/api/sessions/{sid}/transcribe", json={"model": T.COHERE_KEY})
        assert r.status_code == 400
        assert T.COHERE_KEY not in c.get("/api/settings").json()["whisper_models"]
        monkeypatch.setattr(T, "cohere_installed", lambda: True)
        assert T.COHERE_KEY in c.get("/api/settings").json()["whisper_models"]
    finally:
        c.post("/api/settings", json={"language": "ca"})
