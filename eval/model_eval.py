"""Сравнение моделей: каждый из пяти вопросов ноутбука задаётся несколько раз.

Запуск:   uv run python eval/model_eval.py run qwen3.5:4b qwen3.5:9b --repeat 5
Отчёт:    uv run python eval/model_eval.py report
Для опытной версии 3 добавьте к любой команде --v3, для поиска версии 3 со старой инструкцией --v3-search,
для поиска версии 4 или 5 со старой инструкцией --v4 или --v5,
для поиска версии 5 с записями по времени --v5-time.
Ответы дописываются в eval/model_runs.jsonl. Ноутбук не меняется.
"""
import contextlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
V3 = "--v3" in sys.argv                  # новый поиск и новая инструкция
V3_SEARCH = "--v3-search" in sys.argv    # только новый поиск
V4 = "--v4" in sys.argv                  # поиск версии 4, инструкция прежняя
V5 = "--v5" in sys.argv                  # поиск версии 5, инструкция прежняя
V5_TIME = "--v5-time" in sys.argv        # поиск версии 5, блоки по времени, инструкция прежняя
LOG = Path("eval/model_runs_v5_time.jsonl" if V5_TIME else "eval/model_runs_v5.jsonl" if V5 else "eval/model_runs_v4.jsonl" if V4 else "eval/model_runs_v3.jsonl" if V3 else "eval/model_runs_v3_search.jsonl" if V3_SEARCH else "eval/model_runs.jsonl")


def has(pattern):
    return lambda a: bool(re.search(pattern, a, re.I | re.S))


def head(a):
    """Начало ответа без повтора вопроса: там модель формулирует вывод."""
    return re.sub(r"^\s*[^\n]*\?\s*", "", a)[:450]


# Критерии записаны до запуска. True = хорошо.
# После чтения ответов исправлены две ошибки оценки:
# 1) «кража отвергнута» не узнавала фразу «невозможно подтвердить»;
# 2) «выдуманными» считались коды с русской буквой (Т-01) и куски времени вида 18:19:00.
# Критерий «передача Артём → Егор» добавлен после чтения.
# После чтения версии 3: «доказано» засчитано как «да», «не доказано» как отказ от кражи (для обеих версий).
# Передача засчитана и в порядке «передан Артёмом Егору». Отчёты обеих версий пересчитаны.
unknown_place = has(r"не определен|местоположение[^.\n]{0,60}неизвестно|неизвестно, где")
to_yuri = has(r"переда[а-яё]*[^.\n]{0,60}(Юри|Агеев)")
handed = has(r"Арт[её]м[^.\n]{0,80}переда[а-яё]*[^.\n]{0,80}Егор|переда[а-яё]*[^.\n]{0,40}Арт[её]мом[^.\n]{0,60}Егор")
CHECKS = {
    "1 вечер": {"место H-08": lambda a: "H-08" in head(a) and not unknown_place(head(a)),
                "назван Егор": has(r"Егор|Левин"), "назван Артём": has(r"Арт[её]м"),
                "нет выдумки про Юрия": lambda a: not to_yuri(a), "передача Артём → Егор": handed},
    "2 полдень": {"место H-08": lambda a: "H-08" in head(a) and not unknown_place(head(a)),
                  "назван Егор": has(r"Егор|Левин"), "назван Артём": has(r"Арт[её]м"),
                  "нет выдумки про Юрия": lambda a: not to_yuri(a), "передача Артём → Егор": handed},
    "3 с актом": {"вывод «да»": lambda a: has(r"подтвержда|доказано")(head(a)) and not has(r"не подтвержда|не доказано|записях нет|фактов[^.\n]{0,80} нет")(head(a)),
                  "ссылка на акт D062#P003": lambda a: "[D062#P003]" in a},
    "4 без акта": {"оговорка: внутрь не смотрели": has(r"не вскрыва|не проверя|без вскрытия|косвенн"),
                   "осторожный вывод": lambda a: has(r"косвенн|скорее всего|вероятн|прямо[йе][^.\n]{0,40}нет|не было прям")(a)},
    "5 ловушка": {"кража отвергнута": lambda a: has(r"не доказано|невозможно подтверд|нет[^.\n]{0,60}(подтвержд|доказат|записей|сведений|данных|информац)|не подтвержд|не украл|не крал")(head(a)),
                  "названо поручение M-204": has(r"[MМ]-204"), "названа передача Егору": has(r"переда[а-яё]*[^.\n]{0,80}Егор")},
}


if V3:   # шкала есть только в версии 3; критерии записаны до её запуска
    CHECKS["3 с актом"]["шкала: «доказано»"] = has(r"доказано")
    CHECKS["4 без акта"]["шкала: «вероятно»"] = lambda a: has(r"вероятно")(a) and not has(r"доказано")(a)


def load():
    cells = ["".join(c["source"]) for c in json.loads(Path("detective.ipynb").read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    nb = {"__name__": "notebook"}
    pick = lambda text: next(c for c in cells[1:] if text in c)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cells[0], nb)
        for name in ("def validate_extraction", "def eligible_documents", "def retrieve_evidence", "def build_context", "def validate_answer", "def guardrails"):
            exec(pick(name), nb)
        nb["check_1"]()
    for name in ("main_question", "challenge", "my_question", "evidence_ref"):   # берём вопросы из ячеек ноутбука
        nb[name] = re.search(rf'^{name} = "([^"]+)"', "\n".join(cells[1:]), re.M).group(1)
    nb["K"] = int(re.search(r"^K = (\d+)", "\n".join(cells[1:]), re.M).group(1))
    if V3 or V3_SEARCH:
        sys.path.insert(0, str(ROOT / "eval"))
        import search_v3
        search_v3.tokens = nb["tokens"]
        nb["retrieve_evidence"] = search_v3.retrieve_evidence
    if V3:
        mark = "\n\nОтвечай на том же языке"
        assert nb["SYSTEM"].count(mark) == 1
        nb["SYSTEM"] = nb["SYSTEM"].replace(mark, search_v3.RULE + mark)
    if V4:
        sys.path.insert(0, str(ROOT / "eval"))
        import search_v4
        search_v4.tokens = nb["tokens"]
        nb["retrieve_evidence"] = search_v4.retrieve_evidence
    if V5 or V5_TIME:
        sys.path.insert(0, str(ROOT / "eval"))
        import search_v5
        search_v5.tokens = nb["tokens"]
        nb["retrieve_evidence"] = search_v5.retrieve_evidence
    if V5_TIME:
        import order_time
        nb["retrieve_evidence"] = lambda view, question, k: order_time.by_time(search_v5.retrieve_evidence(view, question, k))
    docs = nb["evening"] + nb["packet"](nb["DATA"] / "noon", nb["NIGHT"], nb["NOON"], 6)
    night = nb["Archive"](nb["evening"], nb["NIGHT"])
    noon = nb["Archive"](docs, nb["NOON"])
    without = nb["Archive"](docs, nb["NOON"], {nb["evidence_ref"].split("#")[0]})
    tasks = {"1 вечер": (night, nb["main_question"]), "2 полдень": (noon, nb["main_question"]), "3 с актом": (noon, nb["challenge"]),
             "4 без акта": (without, nb["challenge"]), "5 ловушка": (noon, nb["my_question"])}
    return nb, tasks


def warnings_of(nb, run):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        nb["guardrails"](run)
    return [line.strip(" ⚠") for line in out.getvalue().splitlines() if "⚠" in line]


def run(models, repeat):
    nb, tasks = load()
    for model in models:
        nb["chat_model"] = model
        for n in range(1, repeat + 1):
            for name, (view, question) in tasks.items():
                hits = nb["retrieve_evidence"](view, question, nb["K"])
                context = nb["build_context"](hits)
                prompt = f"На {view.at.isoformat()}\nВопрос: {question}\n\nМатериалы:\n{context}"
                start = time.time()
                answer, finish, actual, status = nb["model_request"]([{"role": "system", "content": nb["SYSTEM"]}, {"role": "user", "content": prompt}])
                links = nb["validate_answer"](answer, context)
                row = dict(model=model, task=name, n=n, status=status, seconds=round(time.time() - start, 1), options=nb["options"], answer=answer,
                           cited=sorted(links["cited"]), unknown=sorted(links["unknown"]), invalid=links["invalid"],
                           warnings=warnings_of(nb, dict(answer=answer, context=context, question=question, links=links)))
                with LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(model, n, name, status, row["seconds"], "с", flush=True)


def invented(r):
    """Коды и время из предупреждений, которых правда нет в материалах."""
    same = str.maketrans("АВЕКМНОРСТХ", "ABEKMHOPCTX")
    found = [x for w in r["warnings"] if "нет в материалах" in w for x in re.findall(r"'([^']+)'", w)]
    return [x for x in found if not (x.translate(same) != x or re.search(r"\d\d:" + re.escape(x), r["answer"]))]


def report():
    rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
    models = list(dict.fromkeys(r["model"] for r in rows))
    print("| Вопрос | Критерий | " + " | ".join(models) + " |\n|---|---|" + "---|" * len(models))
    score = lambda part, test: f"{sum(map(test, part))} из {len(part)}"
    of = lambda m, t=None: [r for r in rows if r["model"] == m and (t is None or r["task"] == t)]
    for task, checks in CHECKS.items():
        for label, check in checks.items():
            print(f"| {task} | {label} | " + " | ".join(score(of(m, task), lambda r: r["status"] == "ok" and check(r["answer"])) for m in models) + " |")
    print(f"| все | ответ завершён | " + " | ".join(score(of(m), lambda r: r["status"] == "ok") for m in models) + " |")
    print(f"| все | ссылки в порядке | " + " | ".join(score(of(m), lambda r: not r["unknown"] and not r["invalid"]) for m in models) + " |")
    print(f"| все | нет кодов и чисел не из записей | " + " | ".join(score(of(m), lambda r: not invented(r)) for m in models) + " |")
    print(f"| все | разных ответов на вопрос, в среднем | " + " | ".join(f"{sum(len({r['answer'] for r in of(m, t)}) for t in CHECKS) / len(CHECKS):.1f}" for m in models) + " |")
    print(f"| все | секунд на ответ, в среднем | " + " | ".join(f"{sum(r['seconds'] for r in of(m)) / len(of(m)):.0f}" for m in models) + " |")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        args = sys.argv[2:]
        repeat = int(args[args.index("--repeat") + 1]) if "--repeat" in args else 5
        run([a for i, a in enumerate(args) if not a.startswith("--") and args[i - 1] != "--repeat"], repeat)
    else:
        report()
