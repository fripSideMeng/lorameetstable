def find_table_runs(text):
    lines = text.split("\n")
    runs = []
    i, n = 0, len(lines)
    while i < n:
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        j = i
        while j + 1 < n and lines[j + 1].lstrip().startswith("|"):
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def _segments(lines, runs):
    segs = []
    prev_end = -1
    for (a, b) in runs:
        s = a
        k = a - 1
        while k > prev_end and lines[k].strip() == "":
            k -= 1
        if k > prev_end and lines[k].rstrip().endswith(":"):
            s = k
        segs.append((s, b))
        prev_end = b
    return segs


def move_tables_first(text):
    lines = text.split("\n")
    runs = find_table_runs(text)
    if not runs:
        return text
    segs = _segments(lines, runs)
    moved = set()
    for (s, b) in segs:
        moved.update(range(s, b + 1))
    drop = set()
    for (s, b) in segs:
        before, after = s - 1, b + 1
        if (before >= 0 and after < len(lines)
                and before not in moved and after not in moved
                and lines[before].strip() == "" and lines[after].strip() == ""):
            drop.add(after)
    head = []
    for (s, b) in segs:
        head.extend(lines[s:b + 1])
        head.append("")
    rest = [l for i, l in enumerate(lines) if i not in moved and i not in drop]
    while rest and rest[0].strip() == "":
        rest.pop(0)
    return "\n".join(head + rest)


def find_markdown_table_span(text):
    lines = text.splitlines(keepends=True)
    spans = []
    cursor = 0
    for line in lines:
        spans.append((cursor, cursor + len(line), line))
        cursor += len(line)
    first = None
    for i, (_, _, line) in enumerate(spans):
        if line.lstrip().startswith("|"):
            first = i
            break
    if first is None:
        return None
    last = first
    for i in range(first + 1, len(spans)):
        if spans[i][2].lstrip().startswith("|"):
            last = i
        else:
            break
    return spans[first][0], spans[last][1]