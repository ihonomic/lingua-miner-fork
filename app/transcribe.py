"""faster-whisper transcription with word timestamps + spaCy tokens.

Opcional: Cohere Transcribe 2 (clave «cohere-2»), si está instalado el extra
`cohere` (torch + transformers). En el Mac corre en la GPU (MPS): en las
pruebas fue el más exacto y ~20× más rápido que Whisper turbo en CPU.
"""
import re

from . import jobs, nlp

_MODELS: dict[str, object] = {}

COHERE_KEY = "cohere-2"
COHERE_REPO = "CohereLabs/cohere-transcribe-2.0"
# idiomas de Cohere Transcribe 2 que también tiene LinguaMiner (no: ca, ru, yue)
COHERE_LANGS = {"de", "en", "es", "fr", "it", "ja", "ko", "nl", "pt", "zh"}
# trozos de audio de 35 s por pasada del modelo
_COHERE_BATCH = 8


def cohere_installed() -> bool:
    try:
        import importlib.util
        return all(importlib.util.find_spec(m) for m in ("torch", "transformers", "torchaudio"))
    except Exception:
        return False


def available_models(code: str) -> list[str]:
    """Claves de modelo que ofrece el selector para un idioma: las de Whisper
    del perfil y, si el idioma lo admite y el extra está instalado, Cohere."""
    from . import languages
    keys = list(languages.PROFILES[code]["whisper_models"].keys())
    if code in COHERE_LANGS and cohere_installed():
        keys.append(COHERE_KEY)
    return keys


def _model(key: str):
    from faster_whisper import WhisperModel

    from . import languages
    code = languages.active_code()
    models = languages.PROFILES[code]["whisper_models"]
    cache_key = (code, key)
    if cache_key not in _MODELS:
        _MODELS[cache_key] = WhisperModel(models.get(key) or key,
                                          device="cpu", compute_type="int8")
    return _MODELS[cache_key]


def beam_size(model_key: str) -> int:
    """En CPU, el haz ancho no compensa en los modelos pequeños: small con haz 1
    transcribió lo mismo que con haz 5 en un 37 % del tiempo (5,3× frente a 2×
    tiempo real). Los grandes, que alguien elige a propósito por la calidad,
    mantienen el haz 5."""
    return 1 if "small" in model_key else 5


def transcribe(jid: str, media_path: str, model_key: str,
               duration: float) -> list[dict]:
    """Return segments: {start,end,text,logprob,words:[{w,start,end}],tokens:[...]}"""
    from . import languages
    if model_key == COHERE_KEY:
        return _transcribe_cohere(jid, media_path, languages.active_code())
    jobs.set_progress(jid, 0.01, "Cargando modelo… (la primera vez se descarga)",
                      key="job.model")
    model = _model(model_key)
    # el modelo ya está: lo que viene ahora (VAD sobre todo el audio) tarda
    # minutos en un capítulo largo, así que el mensaje debe reflejarlo — antes
    # se quedaba en «Cargando modelo…» y parecía que no avanzaba
    jobs.set_progress(jid, 0.02, "Analizando el audio… (puede tardar unos minutos)",
                      key="job.audio")
    segments, _info = model.transcribe(
        media_path, language=languages.active_code(), beam_size=beam_size(model_key),
        word_timestamps=True, vad_filter=True)
    out = []
    for seg in segments:
        words = [{"w": w.word.strip(), "start": w.start, "end": w.end}
                 for w in (seg.words or [])]
        out.append({"start": seg.start, "end": seg.end,
                    "text": seg.text.strip(),
                    "logprob": seg.avg_logprob,
                    "words": words,
                    "tokens": nlp.tokenize(seg.text.strip())})
        if duration:
            jobs.set_progress(jid, min(0.99, seg.end / duration),
                              "Transcribiendo…", key="job.transcribing")
    return out


def _cohere_model():
    if "cohere" not in _MODELS:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        if torch.backends.mps.is_available():
            device, dtype = "mps", torch.bfloat16
        elif torch.cuda.is_available():
            device, dtype = "cuda", torch.bfloat16
        else:
            device, dtype = "cpu", torch.float32
        proc = AutoProcessor.from_pretrained(COHERE_REPO)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(COHERE_REPO, dtype=dtype).to(device)
        _MODELS["cohere"] = (proc, model, device, dtype)
    return _MODELS["cohere"]


def _transcribe_cohere(jid: str, media_path: str, code: str) -> list[dict]:
    from faster_whisper.audio import decode_audio

    jobs.set_progress(jid, 0.01, "Cargando modelo… (la primera vez se descarga)",
                      key="job.model")
    proc, model, device, dtype = _cohere_model()
    jobs.set_progress(jid, 0.02, "Analizando el audio… (puede tardar unos minutos)",
                      key="job.audio")
    audio = decode_audio(media_path, sampling_rate=16000)
    inp = proc.apply_transcription_request(audio, language=code)
    inp.pop("audio_chunk_index", None)
    n = inp["input_features"].shape[0]
    hop = proc.feature_extractor.hop_length / proc.feature_extractor.sampling_rate
    lens = (inp["attention_mask"].sum(-1) * hop).tolist()
    words, offset = [], 0.0
    for i in range(0, n, _COHERE_BATCH):
        part = {k: (v[i:i + _COHERE_BATCH].to(device, dtype=dtype) if v.is_floating_point()
                    else v[i:i + _COHERE_BATCH].to(device)) for k, v in inp.items()}
        g = model.generate(**part, return_alignment_logits=True)
        rows = proc.decode(g.sequences, skip_special_tokens=True)
        aligned = proc.align_word_timestamps(rows, g.alignment_logits, part["attention_mask"],
                                             language=code)
        # los tiempos de cada trozo empiezan en 0: se desplazan por lo que
        # duran los trozos anteriores
        for r, a in enumerate(aligned):
            words += [{"w": c["text"].strip(), "start": round(offset + c["timestamp"][0], 2),
                       "end": round(offset + c["timestamp"][1], 2)}
                      for c in a["chunks"] if c["text"].strip()]
            offset += lens[i + r]
        jobs.set_progress(jid, min(0.99, (i + _COHERE_BATCH) / n), "Transcribiendo…",
                          key="job.transcribing")
    return segments_from_words(words, no_space=code in ("zh", "ja"))


# fin de frase: punto, interrogación, exclamación, puntos suspensivos (y los
# de chino/japonés); una pausa larga o una frase demasiado larga también cortan
_SENT_END = re.compile(r"[.!?…。！？]['\"»”)]*$")
_MAX_GAP = 1.5
_MAX_SEG = 15.0


def segments_from_words(words: list[dict], no_space: bool = False) -> list[dict]:
    """Agrupa palabras con tiempos en segmentos de subtítulo como los de Whisper.

    Cohere da el texto por trozos de 35 s, no por frases: aquí se corta al final
    de cada frase, en las pausas de más de 1,5 s y como mucho cada 15 s."""
    out, cur = [], []

    def flush():
        if not cur:
            return
        text = ("" if no_space else " ").join(w["w"] for w in cur).strip()
        out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": text,
                    # Cohere no da la confianza por segmento: 0,0 = sin marcar
                    "logprob": 0.0, "words": list(cur), "tokens": nlp.tokenize(text)})
        cur.clear()

    for w in words:
        if cur and (w["start"] - cur[-1]["end"] > _MAX_GAP
                    or w["end"] - cur[0]["start"] > _MAX_SEG):
            flush()
        cur.append(w)
        if _SENT_END.search(w["w"]):
            flush()
    flush()
    return out


def tokens_for_existing(segs: list[dict]) -> list[dict]:
    """Add tokens to segments parsed from an .srt (no word timestamps)."""
    for s in segs:
        s["words"] = []
        s["logprob"] = 0.0
        s["tokens"] = nlp.tokenize(s["text"])
    return segs
