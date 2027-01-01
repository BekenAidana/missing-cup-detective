"""Поиск версии 1. Нужен только для сравнения, в ноутбуке его уже нет."""
import re
from collections import Counter

import numpy as np

search = None   # готовый поиск курса, его подставляет search_eval.py


def search_v1(view, question, k):
    """Поиск версии 1, по цепочке кодов (ADR 0002). Вернуть список не больше k разных блоков (из search() или view.block(refs)), лучшие первыми."""
    code = re.compile(r"\b[A-Z]{1,4}-\d{1,4}\b")            # коды вида T-01, B-17, XR-52
    rows, _ = view.index(4)                                 # весь архив блоками по 4 строки
    hits = search(view, question, k=len(rows)) if rows else []   # 1. обычный поиск BM25
    if not hits or k < 1:
        return []

    text_score = {tuple(h["refs"]): h["score"] / hits[0]["score"] for h in hits}
    codes = [set(code.findall(r["text"])) for r in rows]    # какие коды есть в каждом блоке
    count = Counter(c for found in codes for c in found)    # в скольких блоках встречается код
    rare = {c: 1 - np.log(n) / np.log(len(rows) + 1) for c, n in count.items()}   # редкий код ценнее

    known = set(code.findall(question))                     # 2. коды, которые уже знаем
    picked = []
    while len(picked) < k:
        docs = {rows[i]["doc"] for i in picked}
        best, best_score = None, 0
        for i, row in enumerate(rows):
            if i in picked:
                continue
            words = text_score.get(tuple(row["refs"]), 0)
            if len(picked) < 1:                         # первые места отдаём обычному поиску
                score = words
            else:                                           # 3. дальше идём по известным кодам
                link = max((rare[c] for c in codes[i] & known), default=0)
                fresh = sum(count[c] > 1 for c in codes[i] - known)   # новые коды ведут дальше
                score = link + 0.2 * words + (0.15 * min(fresh, 2) if link else 0)
                if row["doc"] in docs:                      # другой документ полезнее того же
                    score *= 0.5
            if score > best_score:
                best, best_score = i, score
        if best is None:
            break
        picked.append(best)
        known |= {c for c in codes[best] if 1 < count[c] <= 20}       # 4. запоминаем коды и повторяем
    return [rows[i] for i in picked]
