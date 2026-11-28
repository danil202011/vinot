"""Ноты [(on, off, pitch, ...)] + исходная запись -> нотный лист: MusicXML (music21), PDF и PNG первой страницы
(verovio -> SVG -> PyMuPDF). Ритм (v2, 24.11): rhythm.quantize — доли по огибающей «онсеты нот + звук», выбор
уровня доли, адаптивная сетка внутри доли (1/2/3/4/6/8), размер 2/3/4 доли или 6/8–12/8; при ошибке — старый путь
(librosa.beat_track, сетка 1/16, 4/4). Тональность — music21 analyze('key'). Название и темп печатаются шрифтом Arial поверх листа
(в SVG verovio кириллица и знак ноты зависят от веб-шрифтов, которых у PyMuPDF нет).
"""
import os, re
import numpy as np, librosa

def _find_font():
    for f in ('C:/Windows/Fonts/arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/System/Library/Fonts/Supplemental/Arial.ttf', '/Library/Fonts/Arial.ttf'):
        if os.path.exists(f):
            return f
    return None


FONT = _find_font()        # any TTF with Cyrillic; without one the title is drawn with a built-in font
G = 4                      # делений на долю (шестнадцатые)
MAX_CHORD = 3              # в листе — не больше трёх одновременных нот (MIDI остаётся полным)
VW, VH = 2100, 2800        # страница verovio (десятые доли мм); A4 = 2100x2970, сверху полоса под название


def beat_grid(y, sr):
    """-> (времена долей, темп в BPM). Темп приводится к 55..150 (через долю или вставкой середин)."""
    tempo, bt = librosa.beat.beat_track(y=y, sr=sr, units='time')
    bt = np.asarray(bt, np.float64)
    if len(bt) < 8:
        bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 0.0
        bpm = bpm if 40 < bpm < 240 else 100.0
        bt = np.arange(0, len(y) / sr + 60 / bpm, 60 / bpm)
    p = float(np.median(np.diff(bt)))
    while 60 / p > 150 and len(bt) >= 16:
        bt = bt[::2]; p *= 2
    while 60 / p < 55:
        bt = np.sort(np.concatenate([bt, (bt[:-1] + bt[1:]) / 2])); p /= 2
    return bt, 60 / p


def to_beats(t, bt):
    p0, p1 = bt[1] - bt[0], bt[-1] - bt[-2]
    t = np.asarray(t, np.float64)
    pos = np.interp(t, bt, np.arange(len(bt), dtype=np.float64))
    pos = np.where(t < bt[0], (t - bt[0]) / p0, pos)
    return np.where(t > bt[-1], len(bt) - 1 + (t - bt[-1]) / p1, pos)


def events(notes, bt):
    """Ноты -> [(начало, длительность в четвертях, [высоты])]: одна линия, одновременные ноты — аккорд,
    перекрытие обрезается следующей нотой, пауза в 1/16 между нотами закрывается."""
    on = np.round(to_beats([n[0] for n in notes], bt) * G).astype(int)
    off = np.round(to_beats([n[1] for n in notes], bt) * G).astype(int)
    grp = {}
    for a, b, n in zip(on, off, notes):
        e, ps = grp.setdefault(int(a), [a + 1, set()])
        grp[int(a)] = [max(e, int(b), a + 1), ps | {int(n[2])}]
    starts = sorted(grp)
    if not starts:
        return []
    base = (starts[0] // (4 * G)) * 4 * G
    out = []
    for i, a in enumerate(starts):
        e, ps = grp[a]
        if i + 1 < len(starts):
            nxt = starts[i + 1]
            e = nxt if (e > nxt or nxt - e <= 1) else e
        out.append(((a - base) / G, (e - a) / G, sorted(ps)[-MAX_CHORD:]))
    return out


SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
FLAT = ['C', 'D-', 'D', 'E-', 'E', 'F', 'G-', 'G', 'A-', 'A', 'B-', 'B']


def musicxml(ev, bpm, title, path, ts=(4, 4)):
    from music21 import stream, note, chord, meter, tempo, key, metadata, instrument, clef
    p = stream.Part()
    vn = instrument.Violin()
    vn.partName = vn.partAbbreviation = vn.instrumentName = vn.instrumentAbbreviation = ''   # без подписи у стана
    p.insert(0, vn)
    p.insert(0, clef.TrebleClef())
    p.insert(0, meter.TimeSignature(f'{ts[0]}/{ts[1]}'))
    p.insert(0, tempo.MetronomeMark(number=int(round(bpm))))
    for off, dur, ps in ev:
        el = note.Note(ps[0]) if len(ps) == 1 else chord.Chord(ps)
        el.quarterLength = dur
        p.insert(off, el)
    sharps = 0
    try:
        sharps = p.analyze('key').sharps
        p.insert(0, key.KeySignature(sharps))
    except Exception:
        pass
    names = FLAT if sharps < 0 else SHARP                  # чёрные клавиши — по знакам тональности
    for n in p.recurse().notes:
        for pt in n.pitches:
            m = int(round(pt.ps))
            pt.name, pt.octave = names[m % 12], m // 12 - 1
    p.makeRests(fillGaps=True, inPlace=True)
    sc = stream.Score()
    sc.insert(0, metadata.Metadata(title=title, composer='Скрипнота'))
    sc.insert(0, p.makeNotation())
    sc.write('musicxml', fp=path)
    return path


def flat_svg(s):
    """SVG verovio -> то, что рисует MuPDF: вложенный <svg viewBox> -> <g scale>, обводка из CSS -> атрибуты,
    метка темпа (символ ноты из веб-шрифта) убирается — темп печатается отдельно."""
    o = re.search(r'<svg[^>]*>', s).group(0)
    w = float((re.search(r'viewBox="0 0 ([\d.]+)', o) or re.search(r'width="([\d.]+)', o)).group(1))
    m = re.search(r'<svg class="definition-scale"[^>]*viewBox="0 0 ([\d.]+) [\d.]+"[^>]*>', s)
    s = s[:m.start()] + f'<g transform="scale({w / float(m.group(1))})">' + s[m.end():]
    i = s.rfind('</svg>'); j = s.rfind('</svg>', 0, i)
    s = s[:j] + '</g>' + s[j + 6:]
    s = re.sub(r'<g [^>]*class="tempo"[^>]*>.*?</text>\s*</g>', '', s, flags=re.S)
    s = re.sub(r'<(path|rect|polygon|polyline|ellipse)\b(?![^>]*\sstroke=)', r'<\1 stroke="black"', s)
    return s.replace('currentColor', 'black')


def pdf_png(xml, title, bpm, pdf, png):
    import verovio, fitz
    tk = verovio.toolkit()
    tk.setOptions({'pageWidth': VW, 'pageHeight': VH, 'pageMarginTop': 40, 'pageMarginBottom': 60,
                   'pageMarginLeft': 90, 'pageMarginRight': 90, 'scale': 42, 'header': 'none', 'footer': 'none',
                   'breaks': 'auto', 'adjustPageHeight': False, 'spacingSystem': 10})
    if not tk.loadFile(xml):
        raise RuntimeError('verovio: не прочитал MusicXML')
    n = tk.getPageCount()
    out, font = fitz.open(), (fitz.Font(fontfile=FONT) if FONT else fitz.Font('helv'))
    W, H = fitz.paper_size('a4')
    top = H - W * VH / VW
    for i in range(1, n + 1):
        svg = fitz.open(stream=flat_svg(tk.renderToSVG(i)).encode("utf-8"), filetype="svg")
        src = fitz.open('pdf', svg.convert_to_pdf())
        pg = out.new_page(width=W, height=H)
        pg.show_pdf_page(fitz.Rect(0, top, W, H), src, 0)
        if FONT:
            pg.insert_font(fontname='ar', fontfile=FONT)
        if i == 1:
            fs = 17 if font.text_length(title, 17) < W - 80 else 12
            pg.insert_text(((W - font.text_length(title, fs)) / 2, top * 0.62), title, fontsize=fs, fontname='ar' if FONT else 'helv')
            pg.insert_text((50, top - 4), f'Tempo ≈ {int(round(bpm))}', fontsize=9, fontname='ar' if FONT else 'helv')
        else:
            s = f'{title} — {i}'
            pg.insert_text((W - 40 - font.text_length(s, 9), top * 0.6), s, fontsize=9, fontname='ar' if FONT else 'helv')
    out.save(pdf)
    out[0].get_pixmap(dpi=150).save(png)
    return n


def make(notes, y, sr, title, d, stem='notes'):
    """-> dict(xml, pdf, png, pages, bpm). y — моно-запись (для долей)."""
    ts = (4, 4)
    try:
        import rhythm as RH
        q = RH.quantize([tuple(n[:3]) for n in notes], y, sr, max_chord=MAX_CHORD)
        ev, bpm, ts = q['ev'], q['bpm'], q['ts']
        if ts[1] == 8:
            bpm = bpm / 1.0
        xml = musicxml(ev, bpm, title, os.path.join(d, f'{stem}.musicxml'), ts)
    except Exception:
        bt, bpm = beat_grid(y, sr)
        ev = events(sorted(notes, key=lambda n: (n[0], n[2])), bt)
        ts = (4, 4)
        xml = musicxml(ev, bpm, title, os.path.join(d, f'{stem}.musicxml'))
    pdf, png = os.path.join(d, f'{stem}.pdf'), os.path.join(d, f'{stem}.png')
    pages = pdf_png(xml, title, bpm, pdf, png)
    return dict(xml=xml, pdf=pdf, png=png, pages=pages, bpm=bpm, ts=ts)
