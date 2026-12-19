"""Read and write a single ordered summary tree."""

import html
import json
import os
import re
import tempfile
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile


def node(text, source=None):
    """Create an ordered outline node with a stable ID and optional PDF source."""
    return dict(id=uuid4().hex, text=text, source=source, children=[])


def native(data):
    """Convert a working copy or sentence-keyed map to an editable tree."""
    if not isinstance(data, dict):
        raise ValueError("Expected an object for each JSON node.")
    if isinstance(data.get("text"), str) and isinstance(data.get("children", []), list):
        result = {**node(data["text"]), **data}
        result["children"] = [native(child) for child in data.get("children", [])]
        return result
    if len(data) != 1:
        raise ValueError("The summary must have one root title.")
    title, children = next(iter(data.items()))
    if not isinstance(children, dict):
        raise ValueError("Expected a nested hierarchy of sentence keys.")
    result = node(title)
    result["children"] = [native({key: value}) for key, value in children.items()]
    return result


def markdown(root, depth=0):
    """Yield nested Markdown list items in reading order."""
    text = html.escape(root["text"], quote=False).replace("\n", "<br>")
    yield "    " * depth + "- " + text
    for child in root["children"]:
        yield from markdown(child, depth + 1)


def read_markdown(text):
    """Parse a single-root Markdown list or a title followed by a list."""
    stack = []
    root = None
    for line in text.expandtabs(4).splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"( *)(?:[-+*]|\d+[.)])\s+(.+)", line)
        if root is None and line.startswith("# "):
            indent, label = -1, line[2:]
        elif match:
            indent, label = len(match[1]), match[2]
        elif stack and line.startswith(" "):
            stack[-1][1]["text"] += "\n" + line.strip()
            continue
        else:
            raise ValueError(
                "Use a nested Markdown list with one root, or a # title followed by a list."
            )
        item = node(html.unescape(label.replace("<br>", "\n")))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        if stack:
            stack[-1][1]["children"].append(item)
        elif root is None:
            root = item
        else:
            raise ValueError("The Markdown list needs one root title.")
        stack.append((indent, item))
    if root is None:
        raise ValueError("The Markdown file is empty.")
    return root


def xmind_topic(item):
    """Convert an outline branch to an XMind topic with attached children."""
    return {
        "id": uuid4().hex,
        "class": "topic",
        "title": item["text"],
        "children": {"attached": [xmind_topic(c) for c in item["children"]]},
    }


def read_xmind(path):
    """Read the first sheet from a JSON or legacy XML XMind archive."""

    def topic(data):
        result = node(data["title"])
        result["children"] = [topic(c) for c in data.get("children", {}).get("attached", [])]
        return result

    def xml_topic(elem):
        result = node(elem.findtext("{*}title", default=""))
        for group in elem.findall("{*}children/{*}topics"):
            if group.get("type", "attached") == "attached":
                result["children"].extend(xml_topic(c) for c in group.findall("{*}topic"))
        return result

    with ZipFile(path) as archive:
        if "content.json" in archive.namelist():
            return topic(json.loads(archive.read("content.json"))[0]["rootTopic"])
        elem = ElementTree.fromstring(archive.read("content.xml")).find("{*}sheet/{*}topic")
        if elem is None:
            raise ValueError("The XMind file has no root topic.")
        return xml_topic(elem)


def load_summary(path):
    """Read the summary format indicated by the filename extension."""
    ext = path.suffix.lower()
    if ext == ".xmind":
        return read_xmind(path)
    text = path.read_text(encoding="utf-8-sig")
    if ext == ".json":
        return native(json.loads(text))
    if ext in (".md", ".markdown"):
        return read_markdown(text)
    raise ValueError("Choose Markdown, JSON, or XMind.")


def map_children(item):
    """Build a sentence-keyed hierarchy and reject duplicate sibling keys."""
    children = {}
    for child in item["children"]:
        label = child["text"]
        if label in children:
            raise ValueError(
                f'Two children of "{item["text"]}" have the same text. '
                "Rename one sibling before exporting JSON, or save as Markdown or XMind."
            )
        children[label] = map_children(child)
    return children


def save_summary(path, root, *, working_copy=False):
    """Atomically write an outline export or a metadata-preserving working copy."""
    # Stage beside the destination so a failed export leaves the original intact.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        ext = path.suffix.lower()
        if ext == ".json":
            data = root if working_copy else {root["text"]: map_children(root)}
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        elif ext in (".md", ".markdown"):
            tmp.write_text("\n".join(markdown(root)) + "\n", encoding="utf8")
        elif ext == ".xmind":
            sheet = {
                "id": uuid4().hex,
                "class": "sheet",
                "title": root["text"],
                "rootTopic": xmind_topic(root),
            }
            with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
                archive.writestr("content.json", json.dumps([sheet], ensure_ascii=False))
                archive.writestr("metadata.json", json.dumps({"creator": {"name": "Hierarchize"}}))
                archive.writestr(
                    "manifest.json",
                    json.dumps({"file-entries": {"content.json": {}, "metadata.json": {}}}),
                )
        else:
            raise ValueError("Choose a .md, .json, or .xmind filename.")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
