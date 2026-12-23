"""Article-only ranking for RULER multi-document QA. No question or label input."""
from collections import Counter, defaultdict
import math
import re

_HEADER = re.compile(r"(?m)^Document (\d+):[ \t]*\r?\n")
_TERMS = re.compile(r"[A-Za-z][A-Za-z'-]{2,}|\d{4}")
_STOP = set("the and for with from his her she was were have has which their this that also its into first been when they are born after known american united states english who most during between one other had about but new called over two".split())


def parse_documents(text):
    headers = list(_HEADER.finditer(text))
    documents = []
    for index, header in enumerate(headers):
        if int(header[1]) != index + 1:
            return []
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        title, _, body = text[header.end():end].strip().partition("\n")
        if not body or not title or len(title) > 140 or len(title.split()) > 18:
            return []
        documents.append((title.strip(), body.strip(), header.start(), end))
    return documents


def rank_documents(documents):
    """Build a sparse graph from rare names, shared terms and cross-title mentions."""
    n = len(documents)
    postings = defaultdict(list)
    bodies, titles = [], []
    for i, (title, body, *_) in enumerate(documents):
        titles.append(" ".join(re.findall(r"\w+", title.split(" (")[0].lower())))
        bodies.append(" " + " ".join(re.findall(r"\w+", body.lower())) + " ")
        terms = {}
        for source, weight in ((body, 1.0), (title, 3.0)):
            for word in _TERMS.findall(source):
                token = word.lower()
                if token in _STOP:
                    continue
                strength = weight if word[0].isupper() else 0.32 * weight
                terms[token] = max(terms.get(token, 0), strength)
        for token, strength in terms.items():
            postings[token].append((i, strength))
    edges = [Counter() for _ in documents]
    for items in postings.values():
        if not 2 <= len(items) <= max(12, n // 4):
            continue
        idf = math.log((n + 1) / len(items))
        for j, (a, wa) in enumerate(items):
            for b, wb in items[:j]:
                value = wa * wb * idf
                edges[a][b] += value
                edges[b][a] += value
    for i, title in enumerate(titles):
        if len(title) < 4 or title in _STOP:
            continue
        phrase = " " + title + " "
        for j, body in enumerate(bodies):
            if i != j and phrase in body:
                weight = 35 if " " in title else 12
                edges[i][j] += weight
                edges[j][i] += weight
    strengths = [sum(sorted(row.values(), reverse=True)[:5]) for row in edges]
    return sorted(range(n), key=lambda i: -strengths[i]), strengths
