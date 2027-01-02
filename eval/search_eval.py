"""Сколько нужных строк находит каждый поиск. Модель не вызывается.

Запуск из папки проекта:  uv run python eval/search_eval.py
Подробно, с пропущенными строками:  uv run python eval/search_eval.py --misses
"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "eval"))
import search_v1  # noqa: E402
import search_v3  # noqa: E402
import search_v4  # noqa: E402
import search_v5  # noqa: E402

# Берём код прямо из ноутбука, чтобы проверять именно сданный поиск.
cells = ["".join(c["source"]) for c in json.loads(Path("detective.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
nb = {"__name__": "notebook"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(cells[0], nb)
    for name in ("def validate_extraction", "def eligible_documents", "def retrieve_evidence"):
        exec(next(c for c in cells[1:] if name in c), nb)
    nb["check_1"]()
search_v1.search = nb["search"]
search_v3.tokens = search_v4.tokens = search_v5.tokens = nb["tokens"]

noon_docs = nb["packet"](nb["DATA"] / "noon", nb["NIGHT"], nb["NOON"], 6)
archives = {"вечер": nb["Archive"](nb["evening"], nb["NIGHT"], nb["quarantine"]),
            "полдень": nb["Archive"](nb["evening"] + noon_docs, nb["NOON"], nb["quarantine"])}
sets = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
sets["Другими словами"] = json.loads(Path("eval/questions_holdout.json").read_text(encoding="utf-8"))   # записаны до настройки версии 4
methods = [("BM25, K = 8", lambda v, q: nb["search"](v, q, k=8)),
           ("Версия 1, K = 6", lambda v, q: search_v1.search_v1(v, q, 6)),
           ("Версия 1, K = 8", lambda v, q: search_v1.search_v1(v, q, 8)),
           ("Версия 2, K = 8", lambda v, q: nb["retrieve_evidence"](v, q, 8)),
           ("Версия 3, K = 8 (опыт)", lambda v, q: search_v3.retrieve_evidence(v, q, 8)),
           ("Версия 4, K = 8 (опыт)", lambda v, q: search_v4.retrieve_evidence(v, q, 8)),
           ("Версия 5, K = 8 (опыт)", lambda v, q: search_v5.retrieve_evidence(v, q, 8))]

print("| Поиск | " + " | ".join(sets) + " |")
print("|---" * (len(sets) + 1) + "|")
misses = []
for name, method in methods:
    row = []
    for title, questions in sets.items():
        found = total = 0
        for item in questions:
            refs = {r for hit in method(archives[item["archive"]], item["question"]) for r in hit["refs"]}
            lost = [r for r in item["expected"] if r not in refs]
            total += len(item["expected"])
            found += len(item["expected"]) - len(lost)
            if lost:
                misses.append(f"{name} · {item['archive']} · {item['question']} → {', '.join(lost)}")
        row.append(f"{found} из {total}")
    print(f"| {name} | " + " | ".join(row) + " |")

# Цепочки: вопрос засчитан, только если нашлись все звенья. В звене годится любая из перечисленных строк.
chains = json.loads(Path("eval/chains.json").read_text(encoding="utf-8"))
print("\n| Цепочки целиком | " + " | ".join(chains) + " |")
print("|---" * (len(chains) + 1) + "|")
for name, method in methods:
    row = []
    for title, questions in chains.items():
        whole = 0
        for item in questions:
            refs = {r for hit in method(archives[item["archive"]], item["question"]) for r in hit["refs"]}
            lost = [link[0] for link in item["links"] if not refs & set(link)]
            whole += not lost
            if lost:
                misses.append(f"{name} · цепочка · {item['question']} → {', '.join(lost)}")
        row.append(f"{whole} из {len(questions)}")
    print(f"| {name} | " + " | ".join(row) + " |")
if "--misses" in sys.argv:
    print("\nНе найдено:", *misses, sep="\n  ")
