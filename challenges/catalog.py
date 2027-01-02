"""Read the two FastBio benchmark table formats without network access."""

import re
from html.parser import HTMLParser


def _speed(label):
    # Apply typography only to numeric values. Preserve qualifiers such as
    # "slower vs L4", "~", "geomean", "CPU fallback" and "init-bound".
    label = re.sub(r"(?<=\d)-(?=[~<>≤≥]?\d)", "–", label)
    return re.sub(r"(?<=\d)x\b", "×", label)


def _mode(cells):
    # README embeds the badge, note and labelled fields in a single cell.
    # ADDITIONAL separates these into columns. Both use a break after a badge.
    device = re.search(r"\b(CPU|GPU)\b", cells[0][0])
    if not device:
        raise ValueError(f"Unknown benchmark device in {cells[0]!r}")
    mode = dict(device=device[0], speed="", note="", time="", memory="", parity="")
    if len(cells) == 1:
        first, *lines = cells[0]
        mode["speed"] = _speed(first[device.end():].strip())
        notes = []
        for line in lines:
            label, _, value = line.partition(" ")
            key = label.lower().rstrip(":")
            if key in ("time", "memory", "parity"):
                mode[key] = value
            else:
                notes.append(line)
        mode["note"] = " ".join(notes)
    else:
        _, badge, time, memory, parity = cells
        mode.update(speed=_speed(badge[0]), note=" ".join(badge[1:]),
                    time=" ".join(time), memory=" ".join(memory), parity=" ".join(parity))
    if not mode["speed"]:
        raise ValueError(f"Missing speed label for {cells!r}")
    return mode


class _Benchmarks(HTMLParser):
    def __init__(self, extra):
        super().__init__(convert_charrefs=True)
        self.extra = extra
        self.tools = []
        self.track = ""
        self.tool = self.cell = None
        self.in_body = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tbody":
            self.in_body = True
            self.tool = None
        if not self.in_body:
            return
        if tag == "tr":
            self.cells = []
            self.path = None
        elif tag in ("td", "th"):
            self.cell = []
        elif self.cell is not None:
            if tag == "br":
                self.cell.append("\n")
            elif tag == "img":
                self.cell.append(" " + attrs.get("alt", ""))
            elif tag == "a" and re.fullmatch(r"tools/[\w.-]+/README\.md", attrs.get("href", "")):
                self.path = attrs["href"]

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data.replace("\n", " "))
        elif not self.in_body:
            # Additional groups use Markdown headings immediately above a table.
            for match in re.finditer(r"^##[ \t]+(.+)$", data, re.MULTILINE):
                self.track = match[1].strip()

    def handle_endtag(self, tag):
        if not self.in_body:
            return
        if tag == "tbody":
            self.in_body = False
        elif tag in ("td", "th"):
            lines = [" ".join(s.split()) for s in "".join(self.cell).split("\n")]
            self.cell = None
            if tag == "th":
                self.track = " ".join(lines)
                self.tool = None
            else:
                self.cells.append(lines)
        elif tag == "tr" and self.cells:
            # A row-spanning tool cell is only present on its first device row.
            if self.path:
                title = self.cells.pop(0)[0]
                self.tool = dict(id=self.path.split("/")[1], title=title, track=self.track,
                                 path=self.path, modes=[], extra=self.extra)
                self.tools.append(self.tool)
            if not self.tool or not self.track:
                raise ValueError(f"Benchmark row lacks a tool or heading: {self.cells!r}")
            self.tool["modes"].append(_mode(self.cells))


def catalog(main_text, extra_text):
    """Return one entry per tool in source order, preserving every device row."""
    tools = []
    for source, extra in ((main_text, False), (extra_text, True)):
        parser = _Benchmarks(extra)
        parser.feed(source)
        parser.close()
        if not parser.tools:
            raise ValueError("No benchmark tables found in " + ("ADDITIONAL" if extra else "README"))
        tools.extend(parser.tools)
    if len({tool["id"] for tool in tools}) != len(tools):
        raise ValueError("Duplicate tool ID in FastBio benchmark tables")
    return tools
