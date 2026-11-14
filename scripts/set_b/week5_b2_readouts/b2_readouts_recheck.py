"""Week 5 B2: the second check of Track C's robustness readouts, sets (a) and (b), from committed files.

Written by team iuha (Track B). The readouts are accuracies measured on a GPU, so what a second check from committed
files can confirm is that every reported number is the one measured, and that the files agree with each other and
with the earlier tasks they cite:

  set (b)  week 5 C1's accuracy under Gaussian noise (scripts/set_b/week5_c1/noise_accuracy.*), beside week 4 C2's
           PGD-20 accuracy (scripts/set_b/week4_c2/manipulation_check.json);
  set (a)  week 5 C3's noise and PGD-20 accuracy (scripts/set_a/week5_c3/set_a_robustness_resnet50.*, PR #71),
           beside week 3 C6's top-1 accuracy (scripts/set_a/week3_c6/set_a_c6_resnet50.json).

Per set:
  * the CSV holds the JSON's per-model numbers, and the tables in the .md and the README print them (two places);
  * set (b)'s means over the three runs, recomputed here, are the ones the .md and the README print;
  * every accuracy is a whole number of images out of the set's image count;
  * each noise norm is sigma times the mean input norm;
  * each model's clean accuracy equals the earlier task's (C2's for set (b), C6's for set (a)), and set (b)'s PGD-20
    column is C2's value for that model; set (a)'s PGD step is 2.5 epsilon / steps, as its README states.

Files are read through git at pinned commits. Writes b2_readouts_recheck.json and .md here; exits 1 if a check fails.

  git fetch origin pull/71/head
  uv run python scripts/set_b/week5_b2_readouts/b2_readouts_recheck.py
"""

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
C1_REF = "7d20359637862d4e035ee6c6bcd013b3297d8b1e"   # week 5 C1's results commit (set (b) noise), on main
MAIN_REF = "920ded2eb77a7aa53ff50d928a5ec0f99ec8f50f"  # main, for week 4 C2's and week 3 C6's files
C3_REF = "71d2a62427471ccac86e0458470fdb49bf5f7996"   # PR #71's head (set (a) readouts)
SET_B = "scripts/set_b/week5_c1/"
SET_A = "scripts/set_a/week5_c3/"
C2_JSON = "scripts/set_b/week4_c2/manipulation_check.json"
C6_JSON = "scripts/set_a/week3_c6/set_a_c6_resnet50.json"
SIGMAS = ("0.05", "0.1", "0.2", "0.4")
NOISE_COLUMNS = ("clean", *(f"sigma_{s}" for s in SIGMAS))
PRINTED = 0.005 + 1e-9     # a number printed to two places
REL = 1e-12


def git_file(ref: str, path: str) -> tuple[str, dict]:
    """A file's text at a commit, with the commit and the file's SHA-256, so the output pins what it read."""
    blob = subprocess.check_output(["git", "show", f"{ref}:{path}"])
    return blob.decode("utf-8"), {"path": path, "commit": ref, "sha256": hashlib.sha256(blob).hexdigest()}


def table_rows(markdown: str) -> list[list[str]]:
    """The cells of every markdown table row that is not a header or a rule."""
    rows = []
    for line in markdown.splitlines():
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if re.fullmatch(r"-?\d+(\.\d+)?", cells[-1]):
            rows.append(cells)
    return rows


def printed(rows: list[list[str]], key: tuple, width: int) -> list[float] | None:
    """The last `width` numbers of the table row whose first cells are `key`; None if no such row."""
    for cells in rows:
        if tuple(cells[:len(key)]) == key and len(cells) == len(key) + width:
            return [float(c) for c in cells[len(key):]]
    return None


def check(name: str, ok: bool, detail: str = "") -> dict:
    return {"check": name, "ok": bool(ok), "detail": detail}


def close(printed_values, values) -> bool:
    return printed_values is not None and all(abs(p - v) <= PRINTED for p, v in zip(printed_values, values,
                                                                                    strict=True))


def whole_images(values: list[float], images: int) -> bool:
    return all(abs(v * images / 100 - round(v * images / 100)) < 1e-6 for v in values)


def csv_matches(csv_text: str, models: list[dict], columns: tuple) -> bool:
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    return len(rows) == len(models) and all(float(r[c]) == m[c] for r, m in zip(rows, models, strict=True)
                                            for c in columns)


def noise_norms_ok(summary: dict) -> bool:
    norm = summary["mean_input_norm"]
    return all(abs(summary["noise_norms"][s] - float(s) * norm) <= REL * norm for s in SIGMAS)


def set_b_checks(summary: dict, csv_text: str, md: str, readme: str, c2: dict) -> list[dict]:
    models, columns = summary["models"], (*NOISE_COLUMNS, "pgd20_week4_c2")
    c2_models = {(m["training_epsilon"], m["run"]): m for m in c2["models"]}
    md_rows, readme_rows = table_rows(md), table_rows(readme)
    checks = [check("set (b): twelve models, three per ε", sorted((m["epsilon"], m["run"]) for m in models)
                    == [(e, r) for e in (0.0, 0.01, 0.02, 0.03) for r in (0, 1, 2)]),
              check("set (b): the CSV holds the JSON's numbers", csv_matches(csv_text, models, columns)),
              check("set (b): every accuracy is a whole number of images",
                    whole_images([m[c] for m in models for c in columns], summary["images"])),
              check("set (b): each noise norm is σ × the mean input norm", noise_norms_ok(summary)),
              check("set (b): clean accuracy equals week 4 C2's",
                    all(m["clean"] == c2_models[(m["epsilon"], m["run"])]["clean_accuracy"] for m in models)),
              check("set (b): the PGD-20 column is week 4 C2's",
                    all(m["pgd20_week4_c2"] == c2_models[(m["epsilon"], m["run"])]["pgd20_accuracy"]
                        for m in models)),
              check("set (b): the .md prints every model's numbers", all(
                  close(printed(md_rows, (m["group"], f"{m['epsilon']:g}", str(m["run"])), len(columns)),
                        [m[c] for c in columns]) for m in models))]
    for eps in (0.0, 0.01, 0.02, 0.03):
        mean = [sum(m[c] for m in models if m["epsilon"] == eps) / 3 for c in columns]
        for where, rows in ((".md", md_rows), ("README", readme_rows)):
            got = printed(rows, (f"{eps:g}",), len(columns))
            checks.append(check(f"set (b): the {where}'s mean at ε = {eps:g} is the three runs' mean",
                                close(got, mean), f"recomputed {[round(v, 4) for v in mean]}, printed {got}"))
    return checks


def set_a_checks(summary: dict, csv_text: str, md: str, readme: str, c6: dict) -> list[dict]:
    models, columns = summary["models"], (*NOISE_COLUMNS, "pgd20")
    md_rows, readme_rows = table_rows(md), table_rows(readme)
    top1 = dict(zip(c6["epsilons"], c6["top1_accuracy"], strict=True))
    pgd = summary["pgd"]
    checks = [check("set (a): four models, ℓ2 ε = 0, 1, 3, 5", [m["l2_epsilon"] for m in models] == [0, 1, 3, 5]),
              check("set (a): the CSV holds the JSON's numbers", csv_matches(csv_text, models, columns)),
              check("set (a): every accuracy is a whole number of images",
                    whole_images([m[c] for m in models for c in columns], summary["images"])),
              check("set (a): each noise norm is σ × the mean input norm", noise_norms_ok(summary)),
              check("set (a): clean accuracy equals week 3 C6's top-1",
                    all(m["clean"] == top1[m["l2_epsilon"]] for m in models)),
              check("set (a): the PGD step is 2.5 ε / steps",
                    abs(pgd["step_size"] - 2.5 * pgd["epsilon"] / pgd["steps"]) <= REL)]
    for where, rows in ((".md", md_rows), ("README", readme_rows)):
        checks.append(check(f"set (a): the {where} prints every model's numbers", all(
            close(printed(rows, (str(m["l2_epsilon"]),), len(columns)), [m[c] for c in columns]) for m in models)))
    return checks


def markdown(result: dict) -> str:
    word = "agree" if result["agree"] else "DIFFER"
    passed = sum(c["ok"] for c in result["checks"])
    lines = [f"# Week 5 B2: sets (a) and (b)'s robustness readouts, rechecked from committed files: they {word}", "",
             f"Checks passed: {passed} of {len(result['checks'])}.", "", "| Check | Result |", "| --- | --- |"]
    lines += [f"| {c['check']} | {'pass' if c['ok'] else 'FAIL: ' + c['detail']} |" for c in result["checks"]]
    lines += ["", "**Read:**", ""]
    lines += [f"- `{i['path']}` at `{i['commit'][:7]}`, SHA-256 `{i['sha256'][:16]}…`" for i in result["inputs"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    names_b = ("noise_accuracy.json", "noise_accuracy.csv", "noise_accuracy.md", "README.md")
    names_a = ("set_a_robustness_resnet50.json", "set_a_robustness_resnet50.csv", "set_a_robustness_resnet50.md",
               "README.md")
    try:
        b = [git_file(C1_REF, SET_B + n) for n in names_b]
        a = [git_file(C3_REF, SET_A + n) for n in names_a]
        c2, c6 = git_file(MAIN_REF, C2_JSON), git_file(MAIN_REF, C6_JSON)
    except subprocess.CalledProcessError as error:
        sys.exit(f"cannot read C's files ({error}); run: git fetch origin pull/71/head")
    checks = set_b_checks(json.loads(b[0][0]), b[1][0], b[2][0], b[3][0], json.loads(c2[0]))
    checks += set_a_checks(json.loads(a[0][0]), a[1][0], a[2][0], a[3][0], json.loads(c6[0]))
    result = {"task": "B2", "week": 5, "inputs": [identity for _, identity in (*b, *a, c2, c6)],
              "checks": checks, "agree": all(c["ok"] for c in checks)}
    (HERE / "b2_readouts_recheck.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    report = markdown(result)
    (HERE / "b2_readouts_recheck.md").write_text(report, encoding="utf-8")
    print(report)
    return 0 if result["agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
