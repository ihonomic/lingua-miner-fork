"""Pistas de audio (ARD: normal, «Klare Sprache», audiodescripción, original)."""
from app import stream


def _f(track, h, pref, name):
    return {"format_id": name, "protocol": "https", "url": f"https://x/{name}_{h}.mp4",
            "height": h, "language": track, "language_preference": pref,
            "format_note": f"{h}p", "vcodec": "avc1", "acodec": "mp4a"}


ARD = {"formats": [_f("deu-speech-optimized", 720, -10, "klaresprache"),
                   _f("deu-audio-description", 720, -10, "audiodeskription"),
                   _f("eng", 720, -10, "originalversion"),
                   _f("deu-speech-optimized", 360, -10, "klaresprache"),
                   _f("deu-audio-description", 360, -10, "audiodeskription"),
                   _f("deu", 360, 10, "sendeton"),
                   _f("deu", 720, 10, "sendeton")]}


def test_every_track_is_kept_and_the_normal_sound_comes_first():
    fmts = stream._progressive(ARD)
    assert stream.tracks_of(fmts) == ["deu", "deu-speech-optimized",
                                      "deu-audio-description", "eng"]
    # antes ganaba la primera de la lista: «Klare Sprache»
    assert stream._in_track(fmts, "")[-1]["url"].endswith("sendeton_720.mp4")


def test_a_chosen_track_plays_and_an_unknown_one_falls_back():
    fmts = stream._progressive(ARD)
    ad = stream._in_track(fmts, "deu-audio-description")
    assert [f["height"] for f in ad] == [360, 720]
    assert all("audiodeskription" in f["url"] for f in ad)
    assert stream._in_track(fmts, "klingon")[-1]["url"].endswith("sendeton_720.mp4")


def test_one_track_or_untagged_formats_offer_no_choice():
    one = {"formats": [_f("deu", 720, 10, "a"), _f("deu", 360, 10, "a")]}
    assert stream.tracks_of(stream._progressive(one)) == []
    untagged = {"formats": [_f(None, 720, None, "a")]}
    assert stream.tracks_of(stream._progressive(untagged)) == []


def test_zdf_marks_the_audio_description_in_the_note_not_the_language():
    zdf = {"formats": [_f("deu", 720, 10, "main"), _f("deu", 720, 10, "ad"), _f("eng", 720, -1, "ot")]}
    for f, note in zip(zdf["formats"], ["main", "ad", "ot"]):
        f["format_note"] = note
    fmts = stream._progressive(zdf)
    assert stream.tracks_of(fmts) == ["deu", "deu-audio-description", "eng"]
    assert stream._in_track(fmts, "deu-audio-description")[0]["url"].endswith("ad_720.mp4")
    # la descarga busca las dos formas: ARD (idioma) y ZDF (idioma + «ad»)
    f = stream.format_filter("deu-audio-description")
    assert "b[language=deu-audio-description][height<=720][ext=mp4]" in f
    assert "b[language=deu][format_note=ad][height<=720][ext=mp4]" in f
    assert stream.format_filter("deu;rm -rf") == "" and stream.format_filter("") == ""
