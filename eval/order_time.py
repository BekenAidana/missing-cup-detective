"""Порядок блоков по времени, опыт. Поиск не меняется: те же блоки, тот же текст, другой только порядок.

Время блока: событие, которым блок заканчивается (последняя строка, где время стоит в начале).
Время документа не годится: журнал закрывают вечером, а события в нём дневные. Оно берётся, только если в строках времени нет.
"""
import re
from datetime import datetime

CLOCK = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")


def line_times(block):
    """Первое время в начале каждой строки блока; время позже самой записи это план, его не берём."""
    written = datetime.fromisoformat(block["at"])
    times = []
    for line in block["text"].splitlines():
        if line.startswith("[D"):
            m = CLOCK.search(line.split("] ", 1)[1][:60])
            if m:
                t = written.replace(hour=int(m[1]), minute=int(m[2]), second=0)
                if t <= written:
                    times.append(t)
    return times or [written]


def by_time(blocks):
    return sorted(blocks, key=lambda b: (max(line_times(b)), b["at"], b["refs"]))
