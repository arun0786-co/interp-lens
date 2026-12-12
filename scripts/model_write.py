"""let the outside models (gemini and the local model) write their own documents for this project.

each model gets a disposable snapshot of the last commit (tracked files, small result files, the
council answers). only its own folder is copied back into the repo; everything else it changes in the
snapshot is thrown away.

    gemini  antigravity cli in the snapshot, terminal sandbox on, edits auto-approved (snapshot only)
    local   ollama gets the context as text and answers with the files; written unchanged

two modes:
    default    each model writes docs/models/<name>/report.tex and log.tex; then docs/models/reports.tex
               and docs/models/logs.tex are compiled. a file that does not compile is not taken: the
               previous version stays and the failure is printed.
    --journal  gemini writes its co-written journal chapter docs/journal/coauthors/gemini/chapters.tex;
               if the journal then fails to build, the previous chapter stays.

commit first: the snapshot is `git archive HEAD`.

usage: python scripts/model_write.py [--models gemini,local] [--journal] [--note "what happened since last run"]
"""

import argparse
import datetime
import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT, "docs", "models")
JOURNAL_DIR = os.path.join(ROOT, "docs", "journal")
ALLOWED = (".tex", ".png")
SCRATCH = os.environ.get("MODEL_WRITE_TMP", tempfile.gettempdir())
RESULT_EXT = (".json", ".jsonl", ".csv", ".md", ".txt")
RESULT_DIRS = ("results", "outputs", "runs")
LOCK = os.path.expanduser("~/.cache/model_write_ollama.lock")  # one local-model call at a time on this mac

# what this project is about and what gemini's journal chapter covers; set once per project
PROJECT = ("interp-lens, a local ablation interface for small transformers and a pre-registered study of whether it "
           "helps people find known InterpBench circuits faster than a notebook")
GEMINI_TOPIC = ("from first principles, with worked examples using the project's numbers: how zero and resample "
                "ablation, activation patching and edge attribution patching (its first-order derivation) work; "
                "precision, recall, F1 at known k, the gap and log-gap cuts for hidden k, and AUROC with ties; how tracr "
                "compiles RASP (Select, Aggregate, SelectorWidth) into heads and MLPs and why a fixed input length can hide "
                "a length sub-circuit from ablation; and the study statistics (Williams Latin square, mixed model on log "
                "time, non-inferiority margin, power, linearly weighted kappa with a bootstrap interval)")

PROMPT = """You are {name}, one of two outside models (gemini and a small local model) working with a
graduate student and with the lead researcher on {project}. You are in a snapshot of the project
repository. You may read any file in it. You may create or change files ONLY inside docs/models/{name}/
(LaTeX .tex and .png figures). Anything else you change is discarded.

Useful places: README.md; .bridge/STATUS.md; docs/ (plans, notes, protocol, docs/journal/journal.tex,
the journal written by the lead); src/ and scripts/ (the code); context/council/ (earlier answers and
syntheses from the outside models); context/results/ (small result files). Also docs/models/ (your own
earlier files and the other model's files).

Today is {date}. What happened since your last update: {note}

Write or update two files, as LaTeX fragments (no \\documentclass, no \\begin{{document}}; start with
\\chapter{{...}}; use \\section, \\subsection, itemize, tabular, equations; figures only from .png files
you place in docs/models/{name}/, referenced as models/{name}/file.png):

1. docs/models/{name}/report.tex: YOUR OWN running report that teaches the student, who knows nothing,
   what this project has done and found, from the basics, dated, from its start to today, in your own
   words and with your own judgement of what matters, what is solid and what is weak. Keep earlier
   dated sections; add a new dated section for what is new. Explain every term the first time.
2. docs/models/{name}/log.tex: YOUR OWN log: dated entries of what you did, read, concluded and
   recommended, including where you disagree with the other model or with the lead, and what you think
   should be done next and why.

Rules: follow the writing rules in context/writing_rules.md. Plain English, no em dashes, no filler.
Never name any assistant product or vendor; call the main researcher "the lead". Every number must come
from a file in the snapshot; say which file. If you are not sure of a fact, say so. Cite only papers you
are sure exist. Do not invent results. Use only standard LaTeX that compiles with amsmath, graphicx,
booktabs, longtable.
"""

LOCAL_PROMPT_TAIL = """
You cannot write files. Answer with exactly two blocks:
===REPORT===
(the content of report.tex)
===LOG===
(the content of log.tex)
"""

JOURNAL_PROMPT = """You are {name}, co-writer of the project journal of a graduate student's research
project ({project}), together with the lead researcher. You are in a snapshot of the repository and
may read any file in it. You may create or change files ONLY inside docs/journal/coauthors/{name}/
(.tex and .png). Everything else you change is discarded.

Read first: docs/journal/journal.tex (the journal so far, written by the lead), docs/journal/coauthors/
(your earlier chapter), README.md, .bridge/STATUS.md, docs/, context/council/ (all model discussions and
syntheses), context/results/ (result files), src/ and scripts/.

Today is {date}. Since your last update: {note}

Your assignment: {topic}

Write it as docs/journal/coauthors/{name}/chapters.tex: a LaTeX fragment (no \\documentclass, no
\\begin{{document}}), made of one or more \\chapter{{...}} with sections. The student knows nothing:
explain every term the first time, use worked examples with real numbers from the files (say which
file), dated where it describes work. Be detailed. Keep and extend what you wrote before; add dated
material for what is new. Mark your chapters as written by {name} in the first line of each.
Follow the writing rules in context/writing_rules.md. Plain English, no em dashes, no filler. Never name
any assistant product or vendor; call the main researcher "the lead". Never invent results or
citations; say when unsure. LaTeX: only amsmath, amssymb, graphicx, booktabs, longtable, tabularx,
xcolor (already loaded); figures only from .png files you put in docs/journal/coauthors/{name}/,
referenced as coauthors/{name}/file.png.
"""


def snapshot():
    snap = tempfile.mkdtemp(prefix="mw_snap_", dir=SCRATCH)
    tar = subprocess.run(["git", "-C", ROOT, "archive", "HEAD"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", snap], input=tar, check=True)
    ctx = os.path.join(snap, "context")
    os.makedirs(os.path.join(ctx, "council"), exist_ok=True)
    os.makedirs(os.path.join(ctx, "results"), exist_ok=True)
    for f in glob.glob(os.path.join(ROOT, ".bridge", "council", "*", "*.md")):
        d = os.path.basename(os.path.dirname(f))
        os.makedirs(os.path.join(ctx, "council", d), exist_ok=True)
        shutil.copy(f, os.path.join(ctx, "council", d))
    total = 0
    for top in RESULT_DIRS:  # small result files, including untracked ones
        for f in sorted(glob.glob(os.path.join(ROOT, top, "**", "*"), recursive=True)):
            if not f.endswith(RESULT_EXT) or not os.path.isfile(f) or "/." in f[len(ROOT):]:
                continue
            size = os.path.getsize(f)
            if size > 2_000_000 or total + size > 50_000_000:
                continue
            total += size
            dst = os.path.join(ctx, "results", os.path.relpath(f, ROOT))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(f, dst)
    rules = os.path.expanduser("~/.claude-bridge/skills/natural-writing/SKILL.md")
    if os.path.exists(rules):
        shutil.copy(rules, os.path.join(ctx, "writing_rules.md"))
    if os.path.isdir(MODELS_DIR):
        shutil.copytree(MODELS_DIR, os.path.join(snap, "docs", "models"), dirs_exist_ok=True)
    return snap


def run_gemini(snap, prompt, log):
    p = subprocess.run(["agy", "-p", prompt, "--output-format", "text", "--sandbox",
                        "--dangerously-skip-permissions", "--print-timeout", "3000s"],
                       cwd=snap, capture_output=True, text=True, timeout=3300)
    log["gemini"] = {"exit": p.returncode, "tail": (p.stderr or p.stdout or "")[-400:]}


def tex_safe(t):
    """the small model writes names like run_a in plain text; escape _ # % & outside $...$ math so its
    own words compile. a full document (preamble and all) is cut down to its body."""
    m = re.search(r"\\begin\{document\}(.*?)(\\end\{document\}|$)", t, re.S)
    if m:
        t = m.group(1).replace("\\maketitle", "").strip()
    out, math = [], False
    for i, ch in enumerate(t):
        if ch == "$" and (i == 0 or t[i - 1] != "\\"):
            math = not math
        if not math and ch in "_#%&" and (i == 0 or t[i - 1] != "\\"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def ask_local(text):
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        models = json.load(urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10))["models"]
        body = json.dumps({"model": models[0]["name"], "prompt": text, "stream": False,
                           "options": {"num_ctx": 32768}}).encode()
        req = urllib.request.Request("http://localhost:11434/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=3600))["response"]


def run_local(snap, prompt, log):
    """the local model reads a bundle of the most useful context files as text."""
    parts = []
    files = ["README.md", ".bridge/STATUS.md"] + sorted(
        os.path.relpath(f, snap) for f in glob.glob(os.path.join(snap, "context", "council", "*", "synthesis.md")))
    for rel in files:
        f = os.path.join(snap, rel)
        if os.path.exists(f):
            parts.append(f"--- {rel} ---\n" + open(f, errors="replace").read()[:6000])
    for rel in ("docs/models/local/report.tex", "docs/models/local/log.tex"):
        f = os.path.join(snap, rel)
        if os.path.exists(f):
            parts.append(f"--- your earlier {rel} ---\n" + open(f).read()[:8000])
    ans = ask_local(prompt + LOCAL_PROMPT_TAIL + "\n\n" + "\n\n".join(parts))
    m = re.search(r"===REPORT===(.*?)===LOG===(.*)", ans, re.S)
    d = os.path.join(snap, "docs", "models", "local")
    os.makedirs(d, exist_ok=True)
    if m:
        open(os.path.join(d, "report.tex"), "w").write(tex_safe(m.group(1).strip()) + "\n")
        open(os.path.join(d, "log.tex"), "w").write(tex_safe(m.group(2).strip()) + "\n")
    log["local"] = {"exit": 0 if m else 1, "tail": "" if m else ans[-400:]}


def copy_back(snap, name):
    src = os.path.join(snap, "docs", "models", name)
    dst = os.path.join(MODELS_DIR, name)
    if not os.path.isdir(src):
        return []
    os.makedirs(dst, exist_ok=True)
    taken = []
    for f in os.listdir(src):
        if f.endswith(ALLOWED) and os.path.isfile(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
            taken.append(f)
    return taken


WRAP = r"""\documentclass[11pt]{report}
\usepackage[margin=0.7in]{geometry}
\usepackage{amsmath,amssymb,graphicx,booktabs,longtable,array,xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{fontspec}
\setmainfont{texgyreheros}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\usepackage{parskip}
\graphicspath{{../}}
\title{\Huge\textbf{%TITLE%}\\[6pt]\large %SUB%}
\author{}
\date{compiled %DATE%}
\begin{document}
\maketitle
\tableofcontents
%BODY%
\end{document}
"""


def compile_doc(kind, names, status, backup):
    """kind 'reports' or 'logs'. a model's file that breaks the build goes back to its previous version."""
    fname = "report.tex" if kind == "reports" else "log.tex"
    title = "The models' own reports" if kind == "reports" else "The models' own logs"
    sub = ("each outside model's own running report, written by the model itself" if kind == "reports"
           else "each outside model's own running log of its work and decisions")
    ok = [n for n in names if os.path.exists(os.path.join(MODELS_DIR, n, fname))]

    def build(use):
        body = "\n".join(f"\\part{{{n}}}\n\\input{{{n}/{fname[:-4]}}}" for n in use)
        tex = WRAP.replace("%TITLE%", title).replace("%SUB%", sub).replace(
            "%DATE%", datetime.date.today().isoformat()).replace("%BODY%", body)
        open(os.path.join(MODELS_DIR, f"{kind}.tex"), "w").write(tex)
        r = subprocess.run(["tectonic", "-X", "compile", f"{kind}.tex"], cwd=MODELS_DIR,
                           capture_output=True, text=True)
        return r.returncode == 0, r.stderr[-600:]

    good, err = build(ok)
    if not good:
        keep = []
        for n in ok:  # find the files that build on their own
            if build([n])[0]:
                keep.append(n)
                continue
            status.setdefault("dropped", {})[f"{n}/{fname}"] = build([n])[1]
            prev = os.path.join(backup, n, fname)
            if os.path.exists(prev):  # keep the model's previous version, which did build
                shutil.copy(prev, os.path.join(MODELS_DIR, n, fname))
                if build([n])[0]:
                    keep.append(n)
            else:
                os.remove(os.path.join(MODELS_DIR, n, fname))
        good, err = build(keep)
    status[f"{kind}_built"] = good
    if not good:
        status[f"{kind}_error"] = err


def run_journal(names, note):
    snap = snapshot()
    shutil.copytree(JOURNAL_DIR, os.path.join(snap, "docs", "journal"), dirs_exist_ok=True)
    date = datetime.date.today().strftime("%d %B %Y")
    status, backup = {"runs": {}}, tempfile.mkdtemp(prefix="mw_journal_prev_", dir=SCRATCH)
    shutil.copytree(JOURNAL_DIR, backup, dirs_exist_ok=True)
    for n in names:
        prompt = JOURNAL_PROMPT.format(name=n, date=date, note=note, topic=GEMINI_TOPIC, project=PROJECT)
        try:
            run_gemini(snap, prompt, status["runs"])
        except Exception as e:  # noqa: BLE001
            status["runs"][n] = {"error": f"{type(e).__name__}: {e}"}
        src = os.path.join(snap, "docs", "journal", "coauthors", n)
        dst = os.path.join(JOURNAL_DIR, "coauthors", n)
        taken = []
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if f.endswith(ALLOWED):
                    shutil.copy(os.path.join(src, f), os.path.join(dst, f))
                    taken.append(f)
        status["runs"].setdefault(n, {})["files"] = taken
        r = subprocess.run(["tectonic", "-X", "compile", "journal.tex"], cwd=JOURNAL_DIR,
                           capture_output=True, text=True)
        if r.returncode != 0:  # the new chapter breaks the journal: keep the previous version
            status["runs"][n]["build_error"] = r.stderr[-600:]
            keep = tempfile.mkdtemp(prefix=f"mw_rejected_{n}_", dir=SCRATCH)
            shutil.copytree(dst, keep, dirs_exist_ok=True)
            status["runs"][n]["rejected_copy"] = keep
            shutil.rmtree(dst, ignore_errors=True)
            prev = os.path.join(backup, "coauthors", n)
            if os.path.isdir(prev):
                shutil.copytree(prev, dst)
            subprocess.run(["tectonic", "-X", "compile", "journal.tex"], cwd=JOURNAL_DIR, capture_output=True)
    print(json.dumps(status, indent=1))
    shutil.rmtree(snap, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gemini,local")
    ap.add_argument("--journal", action="store_true", help="gemini co-writes its chapter of docs/journal")
    ap.add_argument("--note", default="(first run: read the repository and write your report and log from scratch)")
    a = ap.parse_args()
    names = [n for n in a.models.split(",") if n in ("gemini", "local")]
    if a.journal:
        run_journal([n for n in names if n == "gemini"], a.note)
        return
    snap = snapshot()
    date = datetime.date.today().strftime("%d %B %Y")
    status = {"runs": {}}
    backup = tempfile.mkdtemp(prefix="mw_models_prev_", dir=SCRATCH)
    if os.path.isdir(MODELS_DIR):
        shutil.copytree(MODELS_DIR, backup, dirs_exist_ok=True)
    for n in names:
        prompt = PROMPT.format(name=n, date=date, note=a.note, project=PROJECT)
        try:
            {"gemini": run_gemini, "local": run_local}[n](snap, prompt, status["runs"])
        except Exception as e:  # noqa: BLE001  a failed model does not stop the other
            status["runs"][n] = {"error": f"{type(e).__name__}: {e}"}
        status["runs"].setdefault(n, {})["files"] = copy_back(snap, n)
    compile_doc("reports", names, status, backup)
    compile_doc("logs", names, status, backup)
    status["previous_versions"] = backup
    print(json.dumps(status, indent=1))
    shutil.rmtree(snap, ignore_errors=True)


if __name__ == "__main__":
    main()
