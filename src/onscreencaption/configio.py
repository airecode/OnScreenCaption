"""Write single values back into config.toml without losing its comments.

Python has no standard TOML *writer*, and the round-trip a naive one would do
(parse to dicts, dump) would throw away every comment in config.toml -- which is
most of the file's value, since it is where the model choice, language codes and
hotkey syntax are documented.

So this edits the text in place, line by line: find the section, find the key,
replace the value, leave everything else exactly as it was.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_value(v) for v in value) + "]"
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _key_pattern(key: str) -> re.Pattern:
    return re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)(.*)$")


def _split_value(rest: str) -> tuple[str, str]:
    """Split 'value   # comment' into (value, comment), respecting quotes.

    A '#' only starts a comment outside a string. Colours are the reason this
    matters: a naive split treats the '#' in "#FFFFFF" as the start of a
    comment, so the value looks empty and the colour itself looks like a
    trailing comment to preserve - and every save appends it again, growing
    text_color = "#FFFFFF"#FFFFFF"#FFFFFF"... until the file no longer parses.
    """
    quote = ""
    for i, ch in enumerate(rest):
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return rest[:i].rstrip(), rest[i:]
    return rest.rstrip(), ""


def set_value(text: str, section: str, key: str, value: Any) -> str:
    """Return `text` with `section.key` set to `value`.

    `section` of "" means the top-level table above the first [header].
    Creates the key (and the section) when missing.
    """
    lines = text.splitlines()
    formatted = format_value(value)
    pattern = _key_pattern(key)

    current = ""
    section_end = -1          # last line index belonging to the target section
    in_section = section == ""

    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if m:
            if in_section and section_end < 0:
                section_end = i
            current = m.group(1)
            in_section = current == section
            continue
        if not in_section:
            continue
        km = pattern.match(line)
        if km:
            # Preserve any trailing comment on the same line.
            _old, comment = _split_value(km.group(2))
            tail = f"  {comment}" if comment else ""
            lines[i] = f"{km.group(1)}{formatted}{tail}"
            return "\n".join(lines) + ("\n" if text.endswith("\n") else "")

    # Key not found: append it to the end of its section.
    if in_section and section_end < 0:
        section_end = len(lines)
    if section_end < 0:
        lines.append("")
        lines.append(f"[{section}]")
        lines.append(f"{key} = {formatted}")
    else:
        while section_end > 0 and not lines[section_end - 1].strip():
            section_end -= 1
        lines.insert(section_end, f"{key} = {formatted}")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def update(path: str | Path, changes: dict[str, Any]) -> None:
    """Apply {"section.key": value, ...} to a config file, in place.

    The file is rewritten atomically so an interrupted save cannot leave a
    half-written config behind.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    for dotted, value in changes.items():
        section, _, key = dotted.rpartition(".")
        text = set_value(text, section, key, value)

    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
