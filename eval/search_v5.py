"""Поиск версии 5, опыт. База: версия 4 (слова, смысл, коды, дочитывание). Добавлено:

Дорожка событий h: строка, где с вещью что-то произошло (передали, приняли, вынесли, уложили) и назван человек.
Она включается, только если вопрос про передачу или путь вещи; тогда на неё уходит половина мест.
"""
import hashlib
import json
import urllib.request
from pathlib import Path
import re
from collections import Counter

import numpy as np

MIX, READ = 0.5, 7500
MOVE = re.compile(r"\b(переда[лнюё]|приня[лтв]|получи[лв]|получен|вручи|отда[лн]|забра[лн]|сда[лн]|выда[лнч]|вход\b|выход\b|уложи|уложен|размещ|убра[лн]|верну[лтв]|возвращ|привез|перенес)", re.I)
ABOUT_MOVE = re.compile(r"\b(кому|чьи руки|через кого|переда|отда|верну|вручи|получил|оказал|попал|доеха|брал|забра|куда|что с)", re.I)
STORE = Path(__file__).with_name("bge_m3.npz")
saved = dict(np.load(STORE)) if STORE.exists() else {}


def vectors(texts):
    """Векторы смысла; новые считает bge-m3 и сохраняет в файл."""
    keys = [hashlib.sha1(x.encode()).hexdigest() for x in texts]
    need = list({k: x for k, x in zip(keys, texts) if k not in saved}.items())
    for n in range(0, len(need), 64):
        part = need[n:n + 64]
        body = json.dumps({"model": "bge-m3", "input": [x for _, x in part]}).encode()
        request = urllib.request.Request("http://localhost:11434/api/embed", body, {"Content-Type": "application/json"})
        for (key, _), v in zip(part, json.load(urllib.request.urlopen(request, timeout=120))["embeddings"]):
            saved[key] = (np.array(v) / np.linalg.norm(v)).astype("float16")
    if need:
        np.savez_compressed(STORE, **saved)
    return np.stack([saved[k] for k in keys]).astype("float32")

# Поиск «доска детектива»: три дорожки по очереди ведут от вопроса к связанным записям
CODE = re.compile(r"\b[A-Z]{1,5}\d*-\d{1,4}\b")
ASK = set("где когда кто кого кому кем что чего чем какой какая какие какое каким как зачем почему куда откуда сколько ли и в на с к у о по из за для от до не это его её ее он она они был была было были бы же а но или то именно".split())

def stem(word):
    """Грубая основа слова: кубок/кубка → кубк, Артём/Артёму → арт."""
    if re.search(r"\d", word):
        return word
    for _ in range(2):
        cut = re.sub(r"(ами|ями|ого|его|ому|ему|ыми|ими|ом|ем|ой|ей|ам|ям|ах|ях|ую|юю|ая|яя|ое|ее|ые|ие|ый|ий|ов|ев|[аяоеыиуюьй])$", "", word)
        word = cut if len(cut) >= 3 else word
    return re.sub(r"ок$", "к", word) if len(word) > 3 else word

def retrieve_evidence(view, question, k):
    """✏️ Ваш поиск. Вернуть список не больше k разных блоков (из search() или view.block(refs)), лучшие первыми."""
    lines, _ = view.index(1)                                            # каждая строка архива отдельно
    if not lines or k < 1:
        return []
    bodies = [r["text"].split("] ", 1)[1] for r in lines]
    words = [Counter(stem(w) for w in tokens(r["title"] + " " + b)) for r, b in zip(lines, bodies)]
    codes = [set(CODE.findall(b)) for b in bodies]
    names = {stem(w.casefold().replace("ё", "е")) for b in bodies for w in re.findall(r"^\d\d:\d\d ([А-ЯЁ][а-яё]+):", b)}   # кто пишет в чатах
    total, df = len(lines), Counter(w for c in words for w in c)
    cf = Counter(c for s in codes for c in s)
    rare = {c: 1 - np.log(n) / np.log(total + 1) for c, n in cf.items()}

    asked = {stem(w) for w in tokens(question) if w not in ASK}
    people = asked & names
    mean = sum(sum(c.values()) for c in words) / total
    def text(i):
        size = 1.5 * (0.25 + 0.75 * sum(words[i].values()) / mean)
        return sum(np.log1p((total - df[w] + .5) / (df[w] + .5)) * words[i][w] * 2.5 / (words[i][w] + size) for w in asked)
    raw = [text(i) for i in range(total)]
    top = max(raw)
    known = {c: 1.0 for c in CODE.findall(question) if c in cf}
    if top <= 0:
        return []
    score_text = [x / top for x in raw]
    same_doc = lambda i, j: 0 <= j < total and lines[j]["doc"] == lines[i]["doc"]
    near = [f"{lines[i]['title']}. " + " ".join(bodies[j] for j in (i - 1, i, i + 1) if same_doc(i, j)) for i in range(total)]   # короткой реплике нужен контекст
    close = vectors(near) @ vectors([question])[0]
    base = close.mean()
    score_mix = [(1 - MIX) * a + MIX * max(0.0, float((c - base) / (close.max() - base))) for a, c in zip(score_text, close)]

    used, docs, blocks = set(), Counter(), []
    def link(i):                                                        # самый редкий из уже известных кодов
        return max((known[c] * rare[c] for c in codes[i] if c in known), default=0)
    def lane_text(i):
        return score_mix[i]
    def lane_chain(i):
        l = link(i)
        return l and l + 0.2 * score_text[i] + 0.1 * min(2, sum(cf[c] > 1 for c in codes[i] - known.keys()))
    def lane_people(i):
        l = link(i)
        return l and any(words[i][p] for p in people) and l + 0.5 * score_text[i]
    def lane_events(i):                                                  # событие: вещь с известным кодом, человек и глагол движения; вопросы не факты
        l = link(i)
        who = sum(1 for p in names if words[i][p])
        return l and who > 0 and "?" not in bodies[i] and bool(MOVE.search(bodies[i])) and l + 0.15 * min(who, 2) + 0.2 * score_text[i]
    def take(lane):                                                     # лучшая строка дорожки и до двух соседей с каждой стороны
        best = max((i for i in range(total) if i not in used), key=lambda i: (lane(i) * 0.6 ** docs[lines[i]["doc"]], -i), default=None)
        if best is None or lane(best) <= 0:
            return False
        same = [j for j in range(total) if lines[j]["doc"] == lines[best]["doc"]]
        first = min(max(best - 2, same[0]), max(same[0], same[-1] - 4))     # у края документа окно сдвигается, но остаётся из пяти строк
        near = [j for j in range(first, first + 5) if 0 <= j < total and j not in used and lines[j]["doc"] == lines[best]["doc"]]
        run = [best]
        for step in (-1, 1):
            j = best + step
            while j in near:
                run.append(j); j += step
        run.sort()
        used.update(run); docs[lines[best]["doc"]] += 1
        blocks.append(view.block([lines[j]["refs"][0] for j in run]))
        strength = max((known[c] for c in codes[best] if c in known), default=1.0)
        for j in run:
            for c in codes[j]:
                if 1 < cf[c] <= 40:
                    known[c] = max(known.get(c, 0), strength)
        return True
    # t: по словам, c: по цепочке кодов, p: человек из вопроса рядом с известным кодом, h: события с вещью
    order = "thhc" if ABOUT_MOVE.search(question) else "tpc" if people else "tccc"
    step = 0
    while len(blocks) < k:
        lane = {"t": lane_text, "c": lane_chain, "p": lane_people, "h": lane_events}[order[step % len(order)]]
        step += 1
        if not (take(lane) or take(lane_text)):
            break
    place = {b["doc"]: n for n, b in enumerate(blocks)}                 # дочитываем найденные документы: строка с известным кодом и соседи
    extra = [j for j in range(total) if lines[j]["doc"] in place and link(j) > 0]
    for best in sorted(extra, key=lambda j: (-(link(j) + 0.2 * score_mix[j]), j)):
        if sum(len(b["text"]) for b in blocks) >= READ:
            break
        n = place[lines[best]["doc"]]
        have = set(blocks[n]["refs"]) | {lines[j]["refs"][0] for j in (best - 1, best, best + 1) if same_doc(best, j)}
        if len(have) > len(blocks[n]["refs"]):
            blocks[n] = view.block([r["refs"][0] for r in lines if r["refs"][0] in have])
    return blocks
