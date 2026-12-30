"""Build the listening comparison: one WAV per voice, one combined WAV and an offline page.

python tools/listen.py --clips "ONNX=dir" --clips "v0.1.0 INT8=dir" --clips "Fixed=dir" --out release/listen

Every directory holds <sentence>-<voice>.wav, mono PCM16 at 24 kHz. The clips of one
sentence and voice are scaled to the same speech level. Nothing else is changed.
"""

import argparse
import base64
import io
import json
import wave
from html import escape
from pathlib import Path

import numpy as np

RATE = 24000
VOICES = ("francesca", "alessandro", "giorgio", "davide")


def read(path):
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path}: expected mono PCM16 at 24 kHz")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768


def encode(x):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.rint(x * 32767).astype("<i2").tobytes())
    return out.getvalue()


def level(x):
    """RMS of the 20 ms frames within 30 dB of the loudest one."""
    n = RATE // 50
    e = (x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)
    return np.sqrt(e[e > e.max() / 1000].mean())


def match(clips, target=0.12, peak=0.95):
    """One common level per comparison, low enough that no clip exceeds the peak."""
    unit = [x / level(x) for x in clips]
    target = min(target, *[peak / abs(x).max() for x in unit])
    return [x * target for x in unit]


def sequence(items, pause):
    """Join (label, samples, pause after) entries and return the start time of each."""
    parts, marks, t = [], [], 0
    for label, x in items:
        marks.append((t / RATE, label))
        gap = np.zeros(int(pause * RATE))
        parts += [x, gap]
        t += len(x) + len(gap)
    return np.concatenate(parts[:-1]), marks


STYLE = """*{box-sizing:border-box}body{max-width:1080px;margin:0 auto;padding:32px 5%;background:#fbfaf7;
color:#1c3133;font:16px/1.5 system-ui}h1{font:2.1rem/1.16 Georgia,serif;margin:0 0 12px}
h2{font-size:1.2rem;margin:32px 0 0}article{display:grid;gap:12px 22px;border-top:1px solid #c6d3d0;padding:14px 0;
grid-template-columns:repeat(auto-fit,minmax(min(250px,100%),1fr))}h3{grid-column:1/-1;font-size:1rem;
font-weight:500;margin:0}label{font-size:.86rem;color:#23655e;font-weight:600}
audio{display:block;width:100%;margin-top:6px}p{color:#4f6263;margin:0 0 8px}"""


def page(names, texts, table):
    out = [
        '<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>KittenTTS Nano voice comparison</title><style>{STYLE}</style>",
        "<main><h1>KittenTTS Nano Italian, voice comparison</h1>",
        (
            f"<p>Each row plays the same voice and sentence: {escape(', '.join(names))}. "
            "The clips in a row have the same speech level.</p>"
        ),
    ]
    for voice in VOICES:
        out.append(f"<section><h2>{voice.title()}</h2>")
        for key, clips in table[voice].items():
            out.append(f'<article><h3 lang="it">{escape(texts.get(key, key))}</h3>')
            for name, x in zip(names, clips, strict=True):
                data = base64.b64encode(encode(x)).decode()
                out.append(
                    f'<label>{escape(name)}<audio controls preload="none" '
                    f'src="data:audio/wav;base64,{data}"></audio></label>'
                )
            out.append("</article>")
        out.append("</section>")
    out.append(
        '</main><script>const all=[...document.querySelectorAll("audio")];'
        "for(const a of all)a.onplay=()=>all.forEach(b=>b!==a&&b.pause())</script></html>"
    )
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clips", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sentences", nargs="+", default=["8", "9", "10"])
    p.add_argument("--texts", type=Path, help="JSON object, sentence id to text")
    a = p.parse_args()
    names, dirs = zip(*[c.rsplit("=", 1) for c in a.clips])
    texts = json.loads(a.texts.read_text()) if a.texts else {}
    a.out.mkdir(parents=True, exist_ok=True)
    table = {
        v: {
            k: match([read(Path(d) / f"{k}-{v}.wav") for d in dirs])
            for k in a.sentences
        }
        for v in VOICES
    }
    timeline = {}

    def write(file, items):
        x, marks = sequence(items, 0.6)
        (a.out / file).write_bytes(encode(x))
        timeline[file] = [{"start_s": round(t, 3), "clip": c} for t, c in marks]
        print(f"\n{file}  {len(x) / RATE:.1f} s")
        for t, c in marks:
            print(f"  {t:7.3f} s  {c}")

    for v in VOICES:
        write(
            f"{v}.wav",
            [
                (f"{k} · {n}", x)
                for k in a.sentences
                for n, x in zip(names, table[v][k])
            ],
        )
    first = a.sentences[0]
    write(
        "four-voices.wav",
        [
            (f"{v.title()} · {n}", x)
            for v in VOICES
            for n, x in zip(names, table[v][first])
        ],
    )
    (a.out / "timeline.json").write_text(json.dumps(timeline, indent=1) + "\n")
    (a.out / "listen.html").write_text(page(names, texts, table))


if __name__ == "__main__":
    main()
