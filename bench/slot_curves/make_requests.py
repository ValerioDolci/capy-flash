#!/usr/bin/env python3
"""Builds the text parts of the slot-curve workload (requests/{en,cs,it,math,code}.jsonl).

Every source is pinned, so the files can be rebuilt and checked:
- en, cs, it: public-domain works on Wikisource, each fetched at a fixed revision (oldid);
- math: GSM8K test questions (openai/grade-school-math at a fixed commit, MIT licence, Copyright (c) 2021
  OpenAI: the notice is in requests/LICENSE-GSM8K);
- code: files of this repository at a fixed tag.

Each line of a request file is {"id", "source", "body"}: body is an OpenAI chat request without the model
(run.py adds it). Greedy, reasoning high, max_tokens 2500, as in the routing dumps the curves were fitted on.

Usage: make_requests.py [--resolve]   (run from the repository root; needs network and git)
  --resolve: print the current revision of every Wikisource page instead (to pin a new one)."""

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

OUT = Path(__file__).resolve().parent / "requests"
UA = {"User-Agent": "capy-flash-slot-curves-workload/1 (https://github.com/ValerioDolci/capy-flash)"}
MAX_TOKENS = 2500
PASSAGE_CHARS = 7000
CODE_CHARS = 30000
CODE_TAG = "v0.16.8"
GSM8K = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
)
GSM8K_COUNT, GSM8K_STRIDE = 24, 50

# (wiki, page, revision, author and work as cited, task). The task asks for the answer in the text's language.
# typos: off (Czech and Italian)
PROSE = {
    "en": [
        (
            "en",
            "Moby-Dick (1851) US edition/Chapter 1",
            10617656,
            "Herman Melville, Moby-Dick (1851), chapter 1",
            "Analyse the narrator's voice in this chapter and the reasons Ishmael gives for going to sea. Discuss the "
            "irony, the imagery of water, and what the chapter sets up for the rest of the novel.",
        ),
        (
            "en",
            "On the Origin of Species (1859)/Chapter III",
            9427109,
            "Charles Darwin, On the Origin of Species (1859), chapter III",
            "Explain Darwin's argument in this passage step by step. Then say what modern biology has "
            "confirmed, corrected or added, with concrete examples.",
        ),
        (
            "en",
            "Pride and Prejudice (1817)/Chapter 1",
            15399108,
            "Jane Austen, Pride and Prejudice, chapter 1",
            "Analyse how Austen uses irony and dialogue to characterise Mr and Mrs Bennet, and what the first sentence "
            "tells the reader about the concerns of the novel.",
        ),
        (
            "en",
            "The Adventures of Sherlock Holmes (1892, US)/A Scandal in Bohemia",
            14121844,
            "Arthur Conan Doyle, A Scandal in Bohemia (1891)",
            "Reconstruct every deduction Holmes makes in this passage, "
            "the evidence behind it and how sound it is. Then write a short original scene in the same style in which "
            "Holmes deduces something about a visitor.",
        ),
        (
            "en",
            "The Federalist (Dawson)/10",
            14634124,
            "James Madison, The Federalist No. 10 (1787)",
            "Summarise Madison's argument about factions and the extended republic, then evaluate it against the "
            "experience of two modern democracies.",
        ),
        (
            "en",
            "Aesthetic Papers/Resistance to Civil Government",
            12940916,
            "Henry David Thoreau, Resistance to Civil Government (1849)",
            "Write a careful critical essay on Thoreau's argument: its premises, its strongest points, the main "
            "objections to it, and how later movements used it.",
        ),
        (
            "en",
            "The Wealth of Nations/Book I/Chapter 1",
            14920736,
            "Adam Smith, The Wealth of Nations (1776), book I, chapter 1",
            "Explain Smith's account of the division of labour with modern examples from manufacturing "
            "and from software, and discuss its limits.",
        ),
        (
            "en",
            "Frankenstein, or the Modern Prometheus (First Edition, 1818)/Volume 1/Chapter 5",
            7469939,
            "Mary Shelley, Frankenstein (1818), volume 1, chapter 5",
            "Analyse the creation scene: the language, the "
            "Gothic elements, Victor's reaction and what it says about responsibility. Compare it with how the theme "
            "appears in debates about technology today.",
        ),
    ],
    "cs": [
        (
            "cs",
            "Babička/I",
            284292,
            "Božena Němcová, Babička (1855), kapitola I",
            "Shrň tuto kapitolu a podrobně charakterizuj babičku: její zvyky, řeč a hodnoty. Vysvětli, proč se Babička "
            "stala klíčovým dílem české literatury. Odpověz česky.",
        ),
        (
            "cs",
            "R.U.R./Předehra",
            288160,
            "Karel Čapek, R.U.R. (1920), předehra",
            "Rozeber předehru: postavy, konflikt a myšlenku robotů. Porovnej Čapkovu představu s dnešní debatou o umělé "
            "inteligenci a automatizaci. Odpověz česky.",
        ),
        (
            "cs",
            "Povídky malostranské/O měkkém srdci paní Rusky",
            343687,
            "Jan Neruda, Povídky malostranské (1878), O měkkém srdci paní Rusky",
            "Rozeber humor a satiru této povídky, postavu paní Rusky a obraz Malé Strany. Jakými prostředky Neruda "
            "pracuje? Odpověz česky.",
        ),
        (
            "cs",
            "Kytice z pověstí národních/Polednice",
            256980,
            "Karel Jaromír Erben, Kytice (1853), Polednice",
            "Vylož baladu sloku po sloce: děj, kompozici, symboly a morální poselství. Srovnej ji s jinou baladou "
            "z Kytice. Odpověz česky.",
        ),
        (
            "cs",
            "Máj (Mácha)/1",
            229411,
            "Karel Hynek Mácha, Máj (1836), první zpěv",
            "Vysvětli první zpěv Máje: děj, obrazy přírody, zvukovou stránku verše a romantické motivy. Proč byl Máj "
            "zprvu přijat kriticky? Odpověz česky.",
        ),
        (
            "cs",
            "Staré pověsti české (1959)/O Libuši",
            293452,
            "Alois Jirásek, Staré pověsti české (1894), O Libuši",
            "Převyprávěj pověst vlastními slovy a vysvětli, co je na ní historické a co mýtické a jakou roli hrála "
            "v národním obrození. Odpověz česky.",
        ),
        (
            "cs",
            "Továrna na absolutno/Kapitola 1",
            256532,
            "Karel Čapek, Továrna na absolutno (1922), kapitola 1",
            "Shrň kapitolu a rozeber Čapkovu satiru. Jakou otázku o technice a víře kniha klade a jak je aktuální dnes? "
            "Odpověz česky.",
        ),
        (
            "cs",
            "Česká otázka/Předmluva k vydání prvému",
            256639,
            "Tomáš Garrigue Masaryk, Česká otázka (1895), předmluva",
            "Shrň Masarykovu argumentaci v této předmluvě a vysvětli její historický kontext. Zhodnoť, které myšlenky "
            "obstály. Odpověz česky.",
        ),
    ],
    "it": [
        (
            "it",
            "I promessi sposi (1840)/Capitolo I",
            3699528,
            "Alessandro Manzoni, I promessi sposi (1840), capitolo I",
            "Riassumi il capitolo e analizza il personaggio di don Abbondio, la descrizione del paesaggio e l'ironia di "
            "Manzoni. Rispondi in italiano.",
        ),
        (
            "it",
            "Le avventure di Pinocchio/Capitolo 12",
            3720662,
            "Carlo Collodi, Le avventure di Pinocchio (1883), capitolo 12",
            "Riassumi il capitolo e analizzane i temi morali, poi scrivi un breve capitolo nuovo nello "
            "stile di Collodi. Rispondi in italiano.",
        ),
        (
            "it",
            "Il Principe/Capitolo XVIII",
            3702267,
            "Niccolò Machiavelli, Il Principe (1532), capitolo XVIII",
            "Spiega l'argomentazione di Machiavelli sul mantenere la parola data e valutala con esempi della politica "
            "moderna. Rispondi in italiano.",
        ),
        (
            "it",
            "Divina Commedia/Inferno/Canto I",
            3857646,
            "Dante Alighieri, Inferno, canto I",
            "Fai la parafrasi del canto e commentane le allegorie: la selva, il colle, le tre fiere, Virgilio. Rispondi "
            "in italiano.",
        ),
        (
            "it",
            "I Malavoglia/Capitolo I",
            3804334,
            "Giovanni Verga, I Malavoglia (1881), capitolo I",
            "Analizza la tecnica narrativa di Verga (impersonalità, discorso indiretto libero, proverbi) e presenta la "
            "famiglia Toscano. Rispondi in italiano.",
        ),
        (
            "it",
            "Operette morali/Dialogo della Natura e di un Islandese",
            3905812,
            "Giacomo Leopardi, Operette morali (1827), Dialogo della Natura e di un Islandese",
            "Spiega la filosofia del dialogo e il pessimismo di Leopardi, poi discuti le obiezioni che gli si possono "
            "muovere oggi. Rispondi in italiano.",
        ),
        (
            "it",
            "Dei delitti e delle pene/Capitolo XXVIII",
            3683021,
            "Cesare Beccaria, Dei delitti e delle pene (1764), Della pena di morte",
            "Spiega l'argomentazione di Beccaria in questo capitolo, il contesto illuminista e l'influenza sul diritto "
            "penale moderno. Rispondi in italiano.",
        ),
        (
            "it",
            "Dialogo sopra i due massimi sistemi del mondo tolemaico e copernicano/Giornata prima",
            3799892,
            "Galileo Galilei, Dialogo sopra i due massimi sistemi (1632), giornata prima",
            "Riassumi le posizioni di Salviati, Sagredo e Simplicio in questo brano e spiega la fisica dietro i loro "
            "argomenti alla luce delle conoscenze moderne. Rispondi in italiano.",
        ),
    ],
}
# typos: on

# (path at CODE_TAG, task)
CODE = [
    (
        "src/models/qwen3_5/qwen4_layer_profile.h",
        "Explain what this header computes and why, then write C++ unit "
        "tests for layer_slot_profile that cover the edge cases (tiny pools, the cap, the exclusive tail).",
    ),
    (
        "src/core/expert_cache_policy.h",
        "Explain this expert cache policy: admission, eviction, decay and the "
        "parameters. Then write a small Python simulator of it that reads a routing trace and reports the hit rate.",
    ),
    (
        "bench/capy_flash/replay.py",
        "Port this script to Go with the same behaviour and output format. Use only the "
        "standard library and comment the non-obvious parts.",
    ),
    (
        "bench/capy_flash/summarize.py",
        "Rewrite this script in Rust with the same behaviour, using serde_json, and add unit tests for the statistics.",
    ),
    (
        "src/ops/message_gate/wide.cu",
        "Explain this CUDA kernel: the thread mapping, the memory accesses and the "
        "reductions. Then suggest concrete optimisations and say how you would measure each one.",
    ),
    (
        "app/capy_app/security.py",
        "Review this module for security problems and edge cases. For each finding give "
        "the scenario and a fix as a unified diff.",
    ),
    (
        "app/capy_app/store.py",
        "Write a thorough pytest test module for this file, with fixtures for temporary "
        "directories, and explain what each test protects.",
    ),
    (
        "app/capy_app/tuning.py",
        "Explain how this tuning flow decides whether a setting is kept, find weaknesses in "
        "the measurement or the decision rule, and propose improvements with code.",
    ),
]


def get(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or i == tries - 1:
                raise
            time.sleep(10 * (i + 1))


def api(wiki, **q):
    time.sleep(1.5)  # Wikimedia asks for serial, unhurried requests
    q.update(format="json", formatversion="2")
    return json.loads(get(f"https://{wiki}.wikisource.org/w/api.php?" + urllib.parse.urlencode(q)))


class Text(HTMLParser):
    """Visible text of a parsed Wikisource page, without headers, notes, page numbers and edit links."""

    SKIP = re.compile(
        r"ws-noexport|ws-header|wst-header|headertemplate|pagenum|reference|mw-editsection|noprint|"
        r"mw-empty-elt|ws-pagenum|navbox|licen[cs]e|mw-heading|wst-pd|PD-|ws-summary|toccolours"
    )
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt", "blockquote"}
    NAV = {
        "English",
        "Wikipedia",
        "Wikibooks",
        "Wikiquote",
        "Wikidata",
        "Commons",
        "Layout 1",
        "Layout 2",
        "Layout 3",
        "Layout 4",
    }
    VOID = {"br", "img", "hr", "meta", "link", "input", "wbr", "col", "area", "source"}

    def __init__(self):
        super().__init__()
        self.out, self.stack = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        skip = bool(self.SKIP.search((a.get("class") or "") + " " + (a.get("id") or ""))) or tag in (
            "style",
            "sup",
            "script",
            "table",
        )
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag in self.VOID:
            return
        self.stack.append(skip or (self.stack[-1] if self.stack else False))

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if self.stack:
            self.stack.pop()
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not (self.stack and self.stack[-1]):
            self.out.append(data)

    def text(self):
        t = "".join(self.out).replace("\xa0", " ")
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r" *\n *", "\n", t)
        # Sister-project and layout links that are not part of the work.
        t = "\n".join(line for line in t.split("\n") if line not in self.NAV)
        return re.sub(r"\n{3,}", "\n\n", t).strip()


def passage(wiki, page, rev):
    html = api(wiki, action="parse", oldid=rev, prop="text")["parse"]["text"]
    p = Text()
    p.feed(html)
    t = p.text()
    if len(t) > PASSAGE_CHARS:  # cut at the last paragraph break before the limit
        cut = t.rfind("\n", 0, PASSAGE_CHARS)
        t = t[: cut if cut > PASSAGE_CHARS // 2 else PASSAGE_CHARS].rstrip() + "\n[…]"
    return t


def body(prompt):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "reasoning_effort": "high",
    }


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "requests,", sum(len(r["body"]["messages"][0]["content"]) for r in rows), "chars")


def main():
    if "--resolve" in sys.argv:
        for part in PROSE.values():
            for wiki, page, *_ in part:
                p = api(wiki, action="query", prop="revisions", titles=page, rvprop="ids", redirects=1)["query"]
                pg = p["pages"][0]
                print(f'("{wiki}", "{pg["title"]}", {pg.get("revisions", [{}])[0].get("revid", "MISSING")}),')
        return
    for lang, part in PROSE.items():
        rows = []
        for i, (wiki, page, rev, cite, task) in enumerate(part):
            text = passage(wiki, page, rev)
            rows.append(
                {
                    "id": f"{lang}-{i}",
                    "source": f"https://{wiki}.wikisource.org/w/index.php?oldid={rev}",
                    "body": body(f"{cite}:\n\n{text}\n\n---\n\n{task}"),
                }
            )
        write(lang, rows)
    qs = [json.loads(line) for line in get(GSM8K).decode().splitlines() if line.strip()]
    write(
        "math",
        [
            {
                "id": f"math-{i}",
                "source": f"GSM8K test #{i * GSM8K_STRIDE}",
                "body": body(
                    qs[i * GSM8K_STRIDE]["question"] + "\n\nSolve this step by step and give the final "
                    "answer on the last line."
                ),
            }
            for i in range(GSM8K_COUNT)
        ],
    )
    rows = []
    for i, (path, task) in enumerate(CODE):
        src = subprocess.run(["git", "show", f"{CODE_TAG}:{path}"], check=True, capture_output=True, text=True).stdout
        if len(src) > CODE_CHARS:
            src = src[:CODE_CHARS] + "\n[… truncated]\n"
        rows.append(
            {
                "id": f"code-{i}",
                "source": f"{path} at {CODE_TAG}",
                "body": body(f"`{path}`:\n\n```\n{src}```\n\n{task}"),
            }
        )
    write("code", rows)


if __name__ == "__main__":
    main()
