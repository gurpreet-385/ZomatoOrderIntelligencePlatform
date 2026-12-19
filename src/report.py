from pathlib import Path

def table(header, rows):
    def cell(value):
        return format(value, ".9g") if isinstance(value, float) else str(value)

    def line(row):
        return "| " + " | ".join(cell(v).replace("|", "&#124;") for v in row) + " |"
    keys = header.split()
    return "\n".join([line(keys), line(["---"]*len(keys)), *map(line, rows)])

def save(path, sections):
    result = "\n\n".join(sections) + "\n"
    Path(path).write_text(result, encoding="utf8")
    print(result)
