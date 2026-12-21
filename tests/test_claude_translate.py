"""Traducción de frases con Claude: OPUS-MT solo si Claude no responde."""
from unittest.mock import patch

from app import main, translate


def test_reply_is_cleaned_to_one_line():
    assert translate.clean_claude_reply("“You get all dressed up.”\n") == "You get all dressed up."
    assert translate.clean_claude_reply("```\n**It hurt like hell.**\n```") == "It hurt like hell."
    assert translate.clean_claude_reply("One.\nTwo.") == "One. Two."


def test_prompt_names_both_languages():
    p = translate.claude_prompt("Deutsch", "English")
    assert "from Deutsch into English" in p


@patch("app.main.translate.sentence", side_effect=lambda t: "OPUS:" + t)
def test_claude_first_by_default(_):
    with patch("app.main.translate.claude_ready", return_value=True), patch("app.main.translate.claude_sentence", return_value="CLAUDE") as c:
        assert main._sentence_es_by("Hallo") == ("CLAUDE", "claude")
        c.assert_called_once()


@patch("app.main.translate.sentence", side_effect=lambda t: "OPUS:" + t)
def test_opus_when_claude_does_not_answer(_):
    with patch("app.main.translate.claude_ready", return_value=True), patch("app.main.translate.claude_sentence", return_value=""):
        assert main._sentence_es_by("Hallo") == ("OPUS:Hallo", "opus")


@patch("app.main.translate.sentence", side_effect=lambda t: "OPUS:" + t)
def test_setting_opus_never_asks_claude(_):
    main.post_settings({"translator": "opus"})
    with patch("app.main.translate.claude_sentence") as c:
        assert main._sentence_es_by("Hallo") == ("OPUS:Hallo", "opus")
        c.assert_not_called()


def test_unknown_translator_is_rejected():
    r = main.post_settings({"translator": "deepl"})
    assert r.status_code == 400


def test_claude_explanation_comes_first_in_the_definition():
    # con Claude, solo su explicación; sin él, las glosas
    assert main._with_explanation("Schale (sich in Schale werfen): to dress up", "peel; husk") == \
        "Schale (sich in Schale werfen): to dress up"
    assert main._with_explanation("", "peel; husk") == "peel; husk"
    with patch("app.main._explain_word", return_value="A (a): b"), \
            patch("app.main._definition_text", return_value="c"):
        assert main._definition("A", "a", "NOUN", "Satz.") == "<b>A</b> (a): b"


def test_explanation_only_with_claude_on_and_reachable():
    with patch("app.main.translate.claude_ready", return_value=True), \
            patch("app.main.translate.claude_word", return_value="X = y") as w:
        assert main._explain_word("Schale", "Ihr werft euch in Schale.") == "X = y"
        main.post_settings({"translator": "opus"})
        assert main._explain_word("Schale", "Ihr werft euch in Schale.") == ""
        w.assert_called_once()
    # Claude no disponible (conftest): nada, ni con el ajuste en Claude
    main.post_settings({"translator": "claude"})
    assert main._explain_word("Schale", "Ihr werft euch in Schale.") == ""


def test_sentence_cards_get_the_key_words():
    with patch("app.main.translate.claude_ready", return_value=True), \
            patch("app.main.translate.claude_key_words", return_value="a = b\nc = d") as k:
        assert main._explain_keys("Ihr werft euch in Schale.") == "a = b\nc = d"
        k.assert_called_once_with("Ihr werft euch in Schale.", True)
    assert main._explain_keys("Ihr werft euch in Schale.") == ""     # sin Claude
    p = translate.claude_key_words_prompt("Deutsch", "English")
    assert "1 to 3" in p and "into" not in p


def test_the_word_from_the_sentence_is_bold_in_the_definition():
    assert main._definition_html("Geschunden (sich schinden): to work yourself to exhaustion\npeel; husk") == \
        "<b>Geschunden</b> (sich schinden): to work yourself to exhaustion<br>peel; husk"
    assert main._definition_html("<x> (y): z") == "<b>&lt;x&gt;</b> (y): z"
    # glosas del Wikcionario: tal cual, escapadas
    assert main._definition_html("clipping of Trabant (East German make of car)") == \
        "clipping of Trabant (East German make of car)"


def test_with_claude_the_word_card_drops_the_opus_word_translation():
    from app import anki
    card = {"paraula": "Takte", "frase": "Ein paar Takte.", "paraula_es": "der Takt — one bar",
            "frase_es": "A few bars.", "definicio": "<b>Takte</b> (der Takt): bars of music"}
    assert anki.build_note(card, "D")["fields"]["ParaulaES"] == ""
    card["definicio"] = "bar, measure"                     # sin Claude: se queda
    assert anki.build_note(card, "D")["fields"]["ParaulaES"] == "der Takt — one bar"
    whole = {**card, "paraula": "Ein paar Takte.", "paraula_es": "A few bars.",
             "definicio": "<b>Takte</b> (der Takt): bars"}  # frase entera: es SU traducción
    assert anki.build_note(whole, "D")["fields"]["ParaulaES"] == "A few bars."


def test_the_word_popup_gets_the_claude_line_in_bold(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main, "_explain_word", lambda sel, sent:
                        "abgeworben (jemanden abwerben): to lure someone away, to poach them")
    r = TestClient(main.app).post("/api/lookup/explain",
                                  json={"selection": "abgeworben", "sentence": "abgeworben. Hier"})
    assert r.json()["html"] == ("<b>abgeworben</b> (jemanden abwerben): "
                                "to lure someone away, to poach them")


def test_the_word_popup_stays_empty_without_claude(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main, "_explain_word", lambda sel, sent: "")
    r = TestClient(main.app).post("/api/lookup/explain", json={"selection": "x", "sentence": "x y"})
    assert r.json()["html"] == ""


def test_words_are_explained_in_simple_german_or_in_english_by_setting():
    simple = translate.claude_word_prompt("German", "English", True)
    assert "in simple German" in simple and "verlegen" in simple and "delouse" not in simple
    base = translate.claude_word_prompt("German", "English", False)
    assert "in English" in base and "delouse" in base and "simple German" not in base
    with patch("app.main.translate.claude_ready", return_value=True), \
            patch("app.main.translate.claude_word", return_value="X = y") as w:
        main._explain_word("Schale", "Ihr werft euch in Schale.")
        assert w.call_args.args[2] is True                          # por defecto: alemán fácil
        main.post_settings({"explain_in": "base"})
        main._explain_word("Schale", "Ihr werft euch in Schale.")
        assert w.call_args.args[2] is False
    assert main.post_settings({"explain_in": "klingon"}).status_code == 400
