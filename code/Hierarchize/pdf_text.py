"""Extract a paper title and geometry-backed sentences from a PDF."""

import itertools
import re
from dataclasses import dataclass

import pymupdf


def paper_title(doc, path):
    """Choose the metadata title, printed title, or filename in that order."""
    metadata = (doc.metadata.get("title") or "").strip()
    if metadata:
        return metadata

    page = doc[0]
    layout = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    lines = []
    for block in layout["blocks"]:
        for line in block.get("lines", []):
            top = line["bbox"][1]
            if top > layout["height"] * 0.45 or line["dir"][0] < 0.95:
                continue
            spans = [span for span in line["spans"] if span["text"].strip()]
            label = "".join(span["text"] for span in line["spans"]).strip()
            if not spans or not any(ch.isalpha() for ch in label):
                continue
            # Weight by text length so a standalone large glyph cannot set a line's size.
            size = sum(len(sp["text"]) * sp["size"] for sp in spans) / sum(
                len(sp["text"]) for sp in spans
            )
            lines.append((top, size, label))
    if not lines:
        return path.stem.replace("_", " ")

    lines.sort(key=lambda line: line[0])
    start = max(range(len(lines)), key=lambda i: lines[i][1])
    top, size, title = lines[start]
    for next_top, next_size, label in lines[start + 1 :]:
        if abs(next_size - size) > 0.05 * size or not 0 < next_top - top <= 1.6 * size:
            break
        title += " " + label
        top = next_top
    return title


def sentences(page):
    """Keep PDF content order and map each excerpt to its printed line fragments."""
    lines = []
    for _, group in itertools.groupby(page.get_text("words"), key=lambda w: w[5:7]):
        words = list(group)
        first = words[0]
        if (
            len(words) == 1
            and first[4].isdigit()
            and (
                first[0] < 35 or first[0] > page.rect.width - 40 or first[1] > page.rect.height - 60
            )
        ):
            continue
        lines.append(words)
    result, fragments, text = [], [], ""
    previous = None

    def finish():
        nonlocal fragments, text
        if text:
            result.append((text, fragments))
        fragments, text = [], ""

    for words in lines:
        first = words[0]
        if previous and (
            first[1] - previous[1] > 19
            or first[1] < previous[1] - 3
            or abs(first[0] - previous[0]) > 65
        ):
            finish()
        previous = first
        fragment = None
        for word in words:
            token = word[4]
            if text.endswith("-") and fragment is None and token[0].islower():
                text = text[:-1] + token
            else:
                text = (text + " " + token).strip()
            rect = pymupdf.Rect(word[:4])
            if fragment is None:
                fragment = rect
                fragments.append(fragment)
            else:
                fragment.include_rect(rect)
            if re.search(r'[.!?][”")\]]*$', token) and not re.fullmatch(
                r"(?:[A-Z]|e\.g|i\.e|al|Fig|Eq|Sec|Dr|vs)\.", token
            ):
                finish()
                fragment = None
    finish()
    return join_columns(result, page.rect.width)


def join_columns(entries, width):
    """Bridge the upward reading-order jump from one column to the next."""
    for boundary in range(1, len(entries)):
        end = entries[boundary - 1][1][-1]
        start = entries[boundary][1][0]
        if not (
            end.x1 <= width * 0.51
            and start.x0 >= width * 0.49
            and start.x0 > end.x1
            and end.y0 - start.y0 > 4 * end.height
        ):
            continue
        left = boundary - 1
        while left >= 0 and "://" in entries[left][0]:
            left -= 1
        if left < 0:
            continue
        prefix, boxes = entries[left]
        if not prefix or re.search(r'[.!?:;][”")\]]*$', prefix):
            continue
        for right in range(boundary, len(entries)):
            suffix, more = entries[right]
            first = more[0]
            if first.x0 < start.x0 - 0.12 * width:
                break
            # A figure caption or footnote can precede the continuing body text.
            if (
                re.match(r"(?:Figure|Table)\s+\d", suffix)
                or not 0.95 < first.height / boxes[-1].height < 1.05
            ):
                continue
            if suffix and (
                suffix[0].islower()
                or suffix[0].isdigit()
                or prefix.endswith("-")
                or len(more) > 1
                and suffix.endswith((".", "!", "?"))
            ):
                joined = prefix[:-1] + suffix if prefix.endswith("-") else prefix + " " + suffix
                entries[left] = joined, boxes + more
                entries[right] = "", more
            break
    return [(text, boxes) for text, boxes in entries if text]


@dataclass
class Segment:
    """Represent a sentence and its printed fragments across pages."""

    text: str
    parts: list  # (zero-based page, original sentence index, printed rectangles)

    def source(self):
        """Build a serializable reference to the original printed sentence."""
        page, index, _ = self.parts[0]
        source = dict(page=page + 1, sentence=index, original=self.text)
        if len(self.parts) > 1:
            source["parts"] = [dict(page=p + 1, sentence=i) for p, i, _ in self.parts]
        return source


def document_segments(doc):
    """Index sentences by page and link continuing text across page boundaries."""
    pages = []
    for number, page in enumerate(doc):
        entries = [
            Segment(text, [(number, i, boxes)]) for i, (text, boxes) in enumerate(sentences(page))
        ]
        pages.append(entries)
        if not number or not entries:
            continue
        # Ignore trailing URL footnotes and look for prose at the left body margin.
        previous = next(
            (
                s
                for s in reversed(pages[number - 1])
                if "://" not in s.text and not s.text.startswith("www.")
            ),
            None,
        )
        if not previous or re.search(r'[.!?:;][”")\]]*$', previous.text):
            continue
        last = previous.parts[-1][2][-1]
        for i, entry in enumerate(entries):
            box = entry.parts[0][2][0]
            if not (
                0.06 < box.x0 / page.rect.width < 0.20 and 0.90 < box.height / last.height < 1.11
            ):
                continue
            if re.match(r"(Figure|Table) \d", entry.text):
                continue
            start = entry.text[0]
            continuation = (
                start.islower()
                or start.isdigit()
                or previous.text.rsplit(maxsplit=1)[-1].lower() in {"of", "for", "the", "and", "in"}
            )
            if continuation:
                separator = "" if previous.text.endswith("-") else " "
                previous.text = previous.text.removesuffix("-") + separator + entry.text
                previous.parts.extend(entry.parts)
                entries[i] = previous
            break
    return pages
