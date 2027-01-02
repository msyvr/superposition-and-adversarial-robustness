"""Replay X6 scores from 36 saved trajectories. No remote access or fitting."""

import hashlib
import io
import json
import tarfile
from pathlib import Path
from statistics import mean

import diagnostic as x

HERE = Path(__file__).resolve().parent
JOB = "13396215"
MERGE = "8398881d685c6fe716e0a19facc333a16bbf415d"
ORIGINAL = HERE.parent / "week10_x6/records"
ARCHIVE = "f11d362645823d0a08038fbf3d9fa62782712986b526e06806866615f7ddf7f8"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(archive):
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as t:
        names = {
            f"diagnostic_only/{a}_{c}_k{k}_{s}.json": (a, c, k, s)
            for a, c, k, s in x.KEYS
        }
        expected = set(names) | {
            "diagnostic_only/report.json",
            "decision118.json",
            "launch.sha256",
            "jobid",
        }
        check(
            len(t.getmembers()) == len(expected)
            and set(t.getnames()) == expected
            and all(m.isfile() and m.size <= 5000000 for m in t),
            "archive identity",
        )

        def read(n):
            return t.extractfile(n).read()

        check(read("jobid").decode().strip() == JOB, "wrong job")
        for name in ("decision118.json", "launch.sha256"):
            check(read(name) == (HERE / name).read_bytes(), name)
        auth = json.loads(read("decision118.json"))
        check(auth["registration_commit"] == MERGE, "registration")
        x.authorize(auth)
        fits = {key: json.loads(read(name)) for name, key in names.items()}
        report = json.loads(read("diagnostic_only/report.json"))
    check(
        x.evidence() == json.loads((ORIGINAL.parent / "evidence.json").read_bytes()),
        "registered evidence",
    )
    old = x.baseline(ORIGINAL, x.evidence())
    calc = x.summarize(old, fits)
    check(report == dict(calc, approval=auth), "mismatched report")
    for c in x.MODES:
        for k in x.KS:
            group = report["gaps"][c][str(k)]
            for key, epoch in (("registered", None), ("at50", 50), ("at150", 150)):
                for i, j in enumerate(x.SEEDS):

                    def score(a, c=c, k=k, j=j, epoch=epoch):
                        idx = a, c, k, j
                        return (
                            old[idx]["error"]
                            if epoch is None
                            else fits[idx]["epoch_scores"][epoch - 1]["error"]
                        )

                    check(
                        score("NCL") - score("CL") == group[key]["by_seed"][i],
                        "independent gap",
                    )
    return report


def render(report):
    rows = report["individual"]
    n = sum(r["drift"] == 0 for r in rows)
    lines = [
        "# X6 training budget diagnostic",
        "",
        f"Job {JOB}. The 50-epoch result in #116 remains the registered reading. {n}/36 scored errors match exactly on repeat at 50. Largest absolute difference {max(abs(r['drift']) for r in rows):.6g}.",
        "",
        "Each entry is NCL minus CL. Each mean uses both reader seeds. Only k = 16 standardized and rescaled are target comparisons. A reversal indicates sensitivity to duration. One checkpoint pair cannot establish convergence or identify a causal effect of class consistency.",
        "",
        "|Condition|k|Original 50|Repeat 50|150, seed 1001|150, seed 1002|Mean 150|Reading at 150|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in x.MODES:
        for k in x.KS:
            g = report["gaps"][c][str(k)]
            a, b = g["at150"]["by_seed"]
            verdict = (
                "NCL higher"
                if min(a, b) > 0
                else "NCL lower"
                if max(a, b) < 0
                else "unresolved"
                if a * b == 0
                else "mixed"
            )
            lines.append(
                f"|{c}|{k}|{g['registered']['mean']:+.6f}|{g['at50']['mean']:+.6f}|{a:+.6f}|{b:+.6f}|{(a + b) / 2:+.6f}|{verdict}|"
            )
    lines += [
        "",
        "|Model|Condition|k|Seed|Original 50|Repeat 50|150|Change 50–150|Dead at 150|Loss decline 141–150|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        t = r["at150"]
        lines.append(
            f"|{r['model']}|{r['condition']}|{r['k']}|{r['seed']}|{r['registered']:.6f}|{r['at50']['error']:.6f}|{t['error']:.6f}|{r['change']:+.6f}|{t['dead_fraction']:.2%}|{t['decline']:+.2%}|"
        )
    return "\n".join(lines) + "\n"


def sign(value):
    return (value > 0) - (value < 0)


def transition(a, b):
    if 0 in (a, b):
        return "tie present"
    return "reversed" if sign(a) != sign(b) else "unchanged"


def paired(report):
    lines = [
        "## Paired NCL minus CL errors",
        "",
        "The first comparison measures repeat variation at 50 epochs. The second follows each refit to 150. The mean row describes the two seeds together. Each condition’s reading depends on the two individual signs.",
        "",
        "|Condition|k|Reader|Original 50|Repeat 50|150|Repeat − original|150 − repeat|Repeat sign|Within-run sign|",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    rows = report["individual"]
    check(len(rows) == 36, "fit count")
    for c in x.MODES:
        for k in x.KS:
            gaps = report["gaps"][c][str(k)]
            triples = []
            for i, seed in enumerate(x.SEEDS):

                def errors(model, c=c, k=k, seed=seed):
                    (r,) = [
                        r
                        for r in rows
                        if (r["model"], r["condition"], r["k"], r["seed"])
                        == (model, c, k, seed)
                    ]
                    return r["registered"], r["at50"]["error"], r["at150"]["error"]

                triple = tuple(
                    ncl - cl
                    for ncl, cl in zip(errors("NCL"), errors("CL"), strict=True)
                )
                a, b, d = triple
                check(
                    gaps["replay_sign_disagreement"][i] == (sign(a) != sign(b)),
                    "repeat direction",
                )
                check(
                    gaps["within_refit_reversal"][i] == (b * d < 0), "within direction"
                )
                triples.append(triple)
            triples.append(tuple(map(mean, zip(*triples, strict=True))))
            for i, (a, b, d) in enumerate(triples):
                label = (*x.SEEDS, "Mean")[i]
                for key, v in zip(
                    ("registered", "at50", "at150"), (a, b, d), strict=True
                ):
                    check(
                        v == (gaps[key]["mean"] if i == 2 else gaps[key]["by_seed"][i]),
                        "paired gap",
                    )
                lines.append(
                    f"|{c}|{k}|{label}|{a:+.8f}|{b:+.8f}|{d:+.8f}|{b - a:+.8f}|{d - b:+.8f}|{transition(a, b)}|{transition(b, d)}|"
                )
    return "\n".join(lines) + "\n"


def main():
    archive = (HERE / "records.tgz").read_bytes()
    check(
        hashlib.sha256(archive).hexdigest() == ARCHIVE,
        "digest",
    )
    report = validate(archive)
    check(
        report == json.loads((HERE / "verified.json").read_bytes()), "verified report"
    )
    text = render(report) + "\n" + paired(report)
    check(
        (HERE / "PAIRED.md").read_text(encoding="utf-8") == text,
        "published table differs",
    )
    print(text.split("|Model|")[0])


if __name__ == "__main__":
    main()
