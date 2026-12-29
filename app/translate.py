"""Softcatalà cat->spa neural translation via CTranslate2 + SentencePiece."""
import os
import re
from pathlib import Path

from . import config, failures

_LEAD = re.compile(r"[^\W\d_]+", re.UNICODE)


def detok(pieces: list[str]) -> str:
    out = "".join(pieces).replace("▁", " ")
    return out.replace("<unk>", "").strip()


def _find_sp(model_dir: Path) -> Path:
    """SentencePiece del modelo. OPUS-MT trae source.spm/target.spm por
    separado (codificamos con el de origen); Softcatalà trae un único
    sp_m.model compartido."""
    src = next(iter(model_dir.glob("**/source.spm")), None)
    if src:
        return src
    for pat in ("**/*.model", "**/*.spm"):
        hits = sorted(model_dir.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError("no SentencePiece model in " + str(model_dir))


class _Engine:
    def __init__(self, model_dir: Path, eos: bool = False,
                 target_token: str | None = None, nllb: dict | None = None):
        import ctranslate2
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=str(_find_sp(model_dir)))
        self.eos = eos                        # OPUS-MT necesita </s> en la fuente
        # modelos multilingües (romance): token de idioma destino al inicio
        self.target_token = target_token
        # NLLB: para pares que OPUS-MT no cubre (el cantonés no tiene modelo
        # bilingüe). Marca el idioma de ORIGEN al inicio y fuerza el de destino
        # como prefijo del decodificador, en vez de un solo token de destino.
        self.nllb = nllb
        ct2_dir = model_dir
        if not (model_dir / "model.bin").exists():
            cands = list(model_dir.glob("**/model.bin"))
            if not cands:
                raise FileNotFoundError("no CT2 model.bin under " + str(model_dir))
            ct2_dir = cands[0].parent
        self.tr = ctranslate2.Translator(str(ct2_dir), device="cpu")

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        toks = self.sp.encode(text, out_type=str)
        if self.nllb:
            src, tgt = self.nllb["src"], self.nllb["tgt"]
            res = self.tr.translate_batch([[src] + toks + ["</s>"]],
                                          target_prefix=[[tgt]],
                                          beam_size=4, max_batch_size=1)
            out = res[0].hypotheses[0]
            if out and out[0] == tgt:        # el prefijo forzado no es traducción
                out = out[1:]
            return detok(out)
        if self.target_token:
            toks = [self.target_token] + toks
        if self.eos:
            toks = toks + ["</s>"]
        res = self.tr.translate_batch([toks], beam_size=2, max_batch_size=1)
        return detok(res[0].hypotheses[0])


def model_dir() -> Path:
    from . import languages
    return config.MODELS_DIR / languages.translate_spec()["dir"]


def is_downloaded() -> bool:
    return model_dir().exists() and any(model_dir().glob("**/model.bin"))


def download():
    from . import languages
    spec = languages.translate_spec()
    if spec.get("zip"):
        _download_and_convert(spec["zip"], model_dir())
    elif spec.get("repo"):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=spec["repo"], local_dir=str(model_dir()))


def _download_and_convert(zip_url: str, dest: Path) -> None:
    """Descarga un modelo Marian de OPUS-MT (.zip) y lo convierte a CT2 sin
    torch. Para pares sin CT2 pre-hecho: p. ej. pt→es vía el modelo
    multilingüe romance itc-itc (no existe un opus-mt-pt-es bilingüe)."""
    import shutil
    import tempfile
    import zipfile

    import requests
    from ctranslate2.converters import OpusMTConverter
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        zpath = tdp / "model.zip"
        with requests.get(zip_url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        srcdir = tdp / "src"
        with zipfile.ZipFile(zpath) as z:
            z.extractall(srcdir)
        OpusMTConverter(str(srcdir)).convert(str(dest), quantization="int8",
                                             force=True)
        # el convertidor no copia el SentencePiece de origen que usa el motor
        shutil.copy(srcdir / "source.spm", dest / "source.spm")


_ENGINES: dict = {}       # motor por par (estudio, base)
_FAILED_AT: dict = {}     # par -> timestamp del último intento fallido
_RETRY_SECS = 60.0        # un corte de red no debe matar el traductor para siempre


def translate(text: str) -> str:
    """Traduce al idioma base activo. Returns '' on any failure (never raises)."""
    import time

    from . import languages
    key = (languages.active_code(), languages.base_code())
    if _ENGINES.get(key) is None:
        last = _FAILED_AT.get(key, 0.0)
        if key in _ENGINES and time.time() - last < _RETRY_SECS:
            return ""                     # fallo reciente: esperar al reintento
        try:
            if not is_downloaded():
                download()
            spec = languages.translate_spec()
            _ENGINES[key] = _Engine(model_dir(), eos=bool(spec.get("eos")),
                                    target_token=spec.get("token"),
                                    nllb=spec.get("nllb"))
            _FAILED_AT.pop(key, None)
        except Exception as e:
            _ENGINES[key] = None
            _FAILED_AT[key] = time.time()
            failures.warn_once(
                f"translate-load-{key}",
                f"no pude cargar el traductor {key[0]}→{key[1]}; las tarjetas "
                "saldrán sin traducción", e)
            return ""
    try:
        return _ENGINES[key].translate(text)
    except Exception as e:
        failures.warn_once(f"translate-run-{key}",
                           f"el traductor {key[0]}→{key[1]} falló al traducir", e)
        return ""


def sentence(text: str) -> str:
    """translate() + reintento decapitalizado cuando el modelo deja la
    primera palabra sin traducir por ir en mayúscula ('Ets molt...' ->
    'Ets muy...'): se decapitaliza, retraduce y recapitaliza."""
    out = translate(text)
    if not out:
        return out
    m = _LEAD.search(text)
    if not m:
        return out
    w = m.group(0)
    if not w[0].isupper() or w.lower() == w or w not in out:
        return out
    from . import forms
    if forms.known_exact(w) or not forms.knows_lower(w):
        return out
    decap = text[:m.start()] + w[0].lower() + w[1:] + text[m.end():]
    out2 = translate(decap)
    if not out2 or w in out2:
        return out
    return out2[:1].upper() + out2[1:]


# ---------- Claude (traducción de frases) ----------
# OPUS-MT traduce palabra por palabra y no conoce las expresiones («sich in
# Schale werfen» → «throw yourself in shell»). Con el ajuste «translator» =
# "claude", las frases las traduce Claude Code (el CLI `claude`, sin
# herramientas ni CLAUDE.md); si no está o falla, OPUS-MT como siempre. Las
# palabras sueltas y los sustantivos siguen en OPUS-MT: son muchas y rápidas.

_CLAUDE_CACHE: dict = {}          # (texto, origen, destino) -> traducción
# «geschunden (sich schinden): to work yourself to exhaustion»
WORD_LINE = re.compile(r"^(?P<word>[^()]+?) \((?P<form>[^()]+)\):\s*(?P<meaning>.+)$")
_CLAUDE_TIMEOUT = 45
_CLAUDE_FAILED_AT = 0.0           # tras un fallo, 5 min sin intentarlo


def claude_ready() -> bool:
    """Hay CLI de Claude y no acaba de fallar (sin sesión, sin red…): si no,
    no tiene sentido esperarle frase a frase."""
    import time
    return claude_path() is not None and time.time() - _CLAUDE_FAILED_AT > 300


def claude_path() -> str | None:
    import shutil
    home = Path.home()
    for p in (home / ".local/bin/claude", home / ".claude/local/claude",
              Path("/opt/homebrew/bin/claude"), Path("/usr/local/bin/claude")):
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return shutil.which("claude")


def claude_prompt(learn: str, base: str) -> str:
    return (
        f"You translate one sentence from {learn} into {base} for a flashcard.\n"
        "- Translate the meaning naturally, the way a native speaker would say it, "
        "not word for word. Render idioms and slang with the matching expression.\n"
        "- If the sentence is incomplete (a fragment of a subtitle), keep the "
        "translation just as incomplete.\n"
        "- Reply with the translation only: no explanation, no quotes, no alternatives.")


def clean_claude_reply(reply: str) -> str:
    """Una línea, sin bloques de código, negritas ni comillas alrededor."""
    lines = [l.strip() for l in reply.splitlines()]
    text = " ".join(l for l in lines if l and not l.startswith("```"))
    return text.replace("**", "").strip(' "„“”«»')


def claude_sentence(text: str) -> str:
    """Traducción de Claude al idioma base activo; '' si no se puede."""
    from . import languages
    text = text.strip()
    if not text:
        return ""
    learn = languages.profile().get("name", languages.active_code())
    base = languages.BASE_NAMES.get(languages.base_code(), languages.base_code())
    return _ask_claude(claude_prompt(learn, base), text,
                       (text, languages.active_code(), languages.base_code()))


def _ask_claude(system: str, user: str, key: tuple, first_line: bool = False,
                lines: bool = False) -> str:
    """Una pregunta al CLI de Claude (sin herramientas ni CLAUDE.md), en una
    línea limpia; '' si no hay Claude o falla (y entonces 5 min sin intentarlo)."""
    import subprocess
    import time

    global _CLAUDE_FAILED_AT
    if key in _CLAUDE_CACHE:
        return _CLAUDE_CACHE[key]
    path = claude_path()
    if not path or not claude_ready():
        return ""
    try:
        r = subprocess.run(
            [path, "-p", "--model", "opus", "--output-format", "text",
             "--system-prompt", system, "--setting-sources", "", "--tools", "",
             "--", user],
            capture_output=True, text=True, timeout=_CLAUDE_TIMEOUT,
            stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        _CLAUDE_FAILED_AT = time.time()
        return ""
    reply = r.stdout if r.returncode == 0 else ""
    if first_line:
        reply = next((l for l in reply.splitlines()
                      if l.strip() and not l.strip().startswith("```")), "")
    if lines:            # una línea por cosa, cada una limpia
        out = "\n".join(c for c in (clean_claude_reply(l).lstrip("-*•0123456789. ").strip()
                                     for l in reply.splitlines()) if c)
    else:
        out = clean_claude_reply(reply)
    if not out:
        _CLAUDE_FAILED_AT = time.time()
    else:
        if len(_CLAUDE_CACHE) > 2000:
            _CLAUDE_CACHE.clear()
        _CLAUDE_CACHE[key] = out
    return out

_FORMAT = (
    "<word> (<dictionary form>): <meaning>\n"
    "- <word>: the word exactly as it appears in the sentence (same spelling and ending).\n"
    "- <dictionary form>: its dictionary form as it is used in this sentence, with everything "
    "that belongs to it: reflexive pronoun, preposition with \"etwas\"/\"jemandem\" (or the "
    "equivalent in that language), separated prefix; nouns with their article. Examples: "
    "\"sich mit etwas abfinden\", \"auf jemanden warten\", \"etwas entlausen\", "
    "\"die Niederlage\". A verb that takes an object gets \"etwas\"/\"jemanden\".\n")


def _meaning(learn: str, base: str, simple: bool) -> str:
    """Qué significa la palabra, no solo su equivalente. simple: en el idioma
    que se aprende con palabras fáciles («verlegen: etwas irgendwohin legen und
    dann nicht mehr wissen, wo es ist»); si no, en la lengua base, como en
    Clipout («etwas entlausen = to get rid of lice in something»). El ajuste
    «explain_in» elige; la traducción de la frase sigue en la lengua base."""
    if simple:
        return (f"- <meaning>: in simple {learn} (easy everyday words, level A2-B1), explain what "
                "it means the way you'd explain it to a friend: one short phrase that makes the "
                "meaning clear. Do not translate it to another language, not a synonym that is "
                "harder than the word itself, no list of senses, no quotes. Match the meaning in "
                "this sentence.\n")
    return (f"- <meaning>: in {base}, explain what it means the way you'd explain it to a "
            "friend: a short phrase that makes the meaning clear, then the closest "
            "equivalent word if there is one. Not just a one-word dictionary gloss, no list "
            "of senses, no quotes. Match the meaning in this sentence.\n")


def _example(simple: bool) -> str:
    return ("Example: verlegt (etwas verlegen): etwas irgendwohin legen und dann nicht mehr "
            "wissen, wo es ist" if simple else
            "Example: entlausen (etwas entlausen): to get rid of lice in something, to delouse it")


def claude_word_prompt(learn: str, base: str, simple: bool = True) -> str:
    """Una línea «palabra (forma de diccionario): significado», como la quiere
    la tarjeta: la palabra de la frase en negrita delante (ver main._definition_html)."""
    return (
        f"You explain one word from a sentence to someone learning {learn}.\n"
        "Reply with exactly one line in this form, nothing else:\n" + _FORMAT + _meaning(learn, base, simple) +
        _example(simple))


def claude_word(word: str, sentence: str, simple: bool = True) -> str:
    """La explicación de Claude de la palabra minada en su frase; '' si no se puede."""
    from . import languages
    word, sentence = word.strip(), sentence.strip()
    if not word or not sentence:
        return ""
    learn = languages.profile().get("name", languages.active_code())
    base = languages.BASE_NAMES.get(languages.base_code(), languages.base_code())
    reply = _ask_claude(claude_word_prompt(learn, base, simple),
                        f"Sentence: {sentence}\nWord: {word}",
                        ("word", word, sentence, languages.active_code(), languages.base_code(), simple),
                        first_line=True)
    return reply.lstrip("-*• ").strip()


def claude_key_words_prompt(learn: str, base: str, simple: bool = True) -> str:
    """Tarjeta de frase entera: Claude elige las palabras que hay que aprender."""
    return (
        f"Someone learning {learn} (level B1-B2) saved this whole sentence as a flashcard.\n"
        "Pick every word or expression in it that is worth learning: idioms, slang, less "
        "common words, words used in a special sense. As many as there are (none if all are "
        "easy). Skip easy everyday words and names.\n"
        "Subtitles often have spelling or transcription mistakes (e.g. \"kregt\" for "
        "\"kriegt\"). If this sentence has any, start your reply with one line: "
        "Fixed: <the whole sentence, corrected>. Fix only real mistakes; keep slang, dialect, "
        "word order and the speaker's own grammar. Then explain the words in their corrected "
        "spelling.\n"
        "Reply with one line per pick, nothing else:\n" + _FORMAT + _meaning(learn, base, simple) +
        _example(simple))


def claude_key_words(sentence: str, simple: bool = True) -> str:
    """Las palabras clave de una frase, explicadas, una por línea; '' si no se puede."""
    from . import languages
    sentence = sentence.strip()
    if not sentence:
        return ""
    learn = languages.profile().get("name", languages.active_code())
    base = languages.BASE_NAMES.get(languages.base_code(), languages.base_code())
    out = _ask_claude(claude_key_words_prompt(learn, base, simple), sentence,
                      ("keys", sentence, languages.active_code(), languages.base_code(), simple),
                      lines=True)
    lines = out.splitlines()
    fixed = [l for l in lines[:1] if FIXED_LINE.match(l)]
    return "\n".join(fixed + [l for l in lines if WORD_LINE.match(l)][:_MAX_KEYS])


_MAX_KEYS = 8          # tope de seguridad; antes eran 3 y se quedaban palabras fuera
FIXED_LINE = re.compile(r"^Fixed:\s*(?P<sentence>.+)$")


def split_fixed(text: str, sentence: str) -> tuple[str, str]:
    """(frase corregida o '', explicaciones) de la respuesta de claude_key_words.
    La corrección solo vale si es la misma frase con erratas arregladas: si
    Claude la reescribió (se parece menos de un 80 %), se ignora."""
    import difflib
    lines = (text or "").splitlines()
    m = FIXED_LINE.match(lines[0]) if lines else None
    if not m:
        return "", text or ""
    rest = "\n".join(lines[1:])
    fixed = m["sentence"].strip()
    if fixed == sentence.strip() or difflib.SequenceMatcher(
            None, fixed.lower(), sentence.lower()).ratio() < 0.8:
        return "", rest
    return fixed, rest
