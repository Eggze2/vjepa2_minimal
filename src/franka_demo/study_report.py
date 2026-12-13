"""Publish an offline study snapshot from the manifest, status and completed scores."""

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import fmean


FILES = {
    "summary.json": "Score", "trace.csv": "Trace", "actions.jsonl": "Actions",
    "simulation.mp4": "Simulation 1×", "wall-clock.mp4": "Wall clock", "video_audit.json": "Video audit",
}
CHECKS = {
    "tcp_within_target": "TCP within 20 mm",
    "started_on_table": "Started on table",
    "sustained_bilateral_contact": "Both fingers in contact for 0.5 s",
    "stable_relative_position": "Relative drift at most 5 mm",
    "started_in_bilateral_grip": "Held at start",
    "final_bilateral_grip": "Held at end",
    "final_lift_from_table": "At least 50 mm above table",
    "within_target": "Object within 20 mm",
    "lifted_in_bilateral_grip": "Lifted 50 mm with both fingers",
    "released_and_clear": "Released and clear by 60 mm",
    "settled_on_table": "Settled on table",
}
COLUMNS = """name task object seed state decisions steps success error_measure initial_error_mm
min_error_mm final_error_mm dx_mm dy_mm dz_mm step_4_success step_4_xy_mm step_4_z_mm
final_tcp_z_mm final_gripper_width_mm relative_drift_mm ever_bilateral_grip final_bilateral_grip
peak_lift_while_held_mm failed_checks simulation_seconds wall_seconds planning_seconds mean_plan_s
peak_gpu_mib video_ready folder""".split()


def _trial(root, item, status):
    name = item["name"]
    folder = Path("trials") / name
    path = root / folder
    steps = sum(n for _, n in item["schedule"])
    current = status.get("trial") == name
    row = dict(name=name, task=item["task"], object=item["setup"]["kind"], seed=item["seed"],
               folder=folder.as_posix(), steps=steps, state="pending", decisions=0, success=None)
    if not (path / "summary.json").exists():
        if current:
            row.update(state="running", decisions=status["decision"])
        elif (path / "actions.jsonl").exists():
            row.update(state="unscored", decisions=None)
        return row

    summary = json.loads((path / "summary.json").read_text())
    score = summary["evaluation"]
    if "final_error_xy_mm" in score:
        dx, dy = score["final_error_xy_mm"]
        dz = None
    else:
        dx, dy, dz = (1000 * (x - goal) for x, goal in zip(
            score["final_tcp_xyz_m"], score["target_tcp_xyz_m"], strict=True))
    fourth = score.get("step_4") or {}
    final = score.get("final", {})
    row.update({key: score[key] for key in COLUMNS if key in score})
    row.update(state="pass" if score["success"] else "fail", decisions=summary["decisions"],
               dx_mm=dx, dy_mm=dy, dz_mm=dz, step_4_success=fourth.get("success"),
               step_4_xy_mm=fourth.get("tcp_to_initial_object_xy_mm"), step_4_z_mm=fourth.get("tcp_z_mm"),
               final_tcp_z_mm=final.get("tcp_z_mm"), final_gripper_width_mm=final.get("gripper_width_mm"),
               relative_drift_mm=final.get("relative_drift_mm"),
               failed_checks=" | ".join(key for key, passed in score["checks"].items() if not passed),
               evaluation=score, simulation_seconds=summary["simulation_seconds"],
               wall_seconds=summary["wall_seconds"], planning_seconds=summary["planning_seconds"],
               mean_plan_s=summary["planning_seconds"] / summary["decisions"],
               peak_gpu_mib=summary.get("peak_gpu_mib"),
               video_ready=all((path / file).is_file()
                               for file in ("simulation.mp4", "wall-clock.mp4", "video_audit.json")))
    return row


def _counts(rows):
    states = Counter(r["state"] for r in rows)
    scored = states["pass"] + states["fail"]
    return dict(total=len(rows), completed=scored, passed=states["pass"], failed=states["fail"],
                running=states["running"], pending=states["pending"], unscored=states["unscored"],
                success_rate=states["pass"] / scored if scored else None,
                decisions=sum(r["decisions"] or 0 for r in rows), steps=sum(r["steps"] for r in rows),
                videos_ready=sum(bool(r.get("video_ready")) for r in rows))


def _groups(rows):
    groups = defaultdict(list)
    for row in rows:
        kind = "all" if row["task"] == "reach" else row["object"]
        groups[row["task"], kind].append(row)
    for (task, kind), group in groups.items():
        errors = [r["final_error_mm"] for r in group if r["success"] is not None]
        yield dict(task=task, object=kind, **_counts(group),
                   mean_final_error_mm=fmean(errors) if errors else None)


def _number(value, spec=".2f"):
    return "—" if value is None else format(value, spec)


def _details(root, row):
    folder = row["folder"]
    path = root / folder
    parts = [f'<p>Seed {row["seed"]}</p>']
    if "evaluation" in row:
        score = row["evaluation"]
        checks = "".join(f'<li class="{"pass" if ok else "fail"}">{"✓" if ok else "✕"} '
                         f'{escape(CHECKS.get(key, key))}</li>' for key, ok in score["checks"].items())
        parts.append(f'<ul>{checks}</ul><p>Initial error {row["initial_error_mm"]:.2f} mm · '
                     f'Minimum {row["min_error_mm"]:.2f} mm · Mean planning {row["mean_plan_s"]:.2f} s · '
                     f'Simulation {row["simulation_seconds"]:.2f} s · Elapsed {row["wall_seconds"]:.2f} s</p>')
        if score.get("step_4"):
            parts.append(f'<p>Step 4 · {"Pass" if row["step_4_success"] else "Fail"} · '
                         f'XY error {row["step_4_xy_mm"]:.1f} mm · TCP Z {row["step_4_z_mm"]:.1f} mm<br>'
                         f'Final · TCP Z {row["final_tcp_z_mm"]:.1f} mm · '
                         f'Finger spacing {row["final_gripper_width_mm"]:.1f} mm · '
                         f'Relative drift {row["relative_drift_mm"]:.2f} mm</p>')
        if "ever_bilateral_grip" in score and not score["ever_bilateral_grip"]:
            parts.append("<p>No sample recorded simultaneous contact at both fingers.</p>")
        if not row["video_ready"]:
            parts.append("<p>Video export or verification pending.</p>")

    frames = [("obs-01.png", "First observation")]
    frames.extend((file.name, "Goal " + file.stem[5:]) for file in sorted(path.glob("goal-*.png")))
    frames.append(("final.png", "Final observation"))
    images = "".join(f'<figure><a href="{folder}/{file}"><img loading="lazy" src="{folder}/{file}" '
                     f'alt="{title}"></a><figcaption>{title}</figcaption></figure>'
                     for file, title in frames if (path / file).is_file())
    links = "".join(f'<a href="{folder}/{file}">{title}</a>' for file, title in FILES.items()
                    if (path / file).is_file() and (not file.endswith(".mp4") or row.get("video_ready")))
    return "".join(parts) + f'<div class="frames">{images}</div><nav>{links}</nav>'


def _attempt(root, row):
    state = row["state"]
    name = escape(row["name"])
    signed = " / ".join(_number(row.get(key), "+.1f") for key in ("dx_mm", "dy_mm", "dz_mm"))
    counts = f'{_number(row["decisions"], "d")} / {row["steps"]}'
    cells = (f'<span>{name}</span><b class="{state}">{state.title()}</b><span>{counts}</span>'
             f'<span>{_number(row.get("final_error_mm"))}</span><span>{signed}</span>')
    if state == "pending":
        return f'<div class="row pending">{cells}</div>'
    return (f'<details id="{name}" {"open" if state == "running" else ""}>'
            f'<summary class="row">{cells}</summary><article>{_details(root, row)}</article></details>')


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#142e38;font:15px/1.6 system-ui,sans-serif;
font-variant-numeric:tabular-nums}main{width:min(1080px,94%);margin:28px auto}header,section{padding:24px;
background:white;border:1px solid #dfe7e7;border-radius:16px;margin-bottom:20px}header{background:#102b3b;color:white}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(23px,4vw,36px)}h2{font-size:21px}small{color:#8be4d3;letter-spacing:1px}
header p{color:#d4e5e9}progress{width:100%;height:13px;accent-color:#078576}nav,.frames,ul,.cards{display:flex;
align-items:center;gap:12px 20px;flex-wrap:wrap}a{color:#006e65;text-underline-offset:3px}header a{color:#8be4d3}
.cards{justify-content:space-between;margin-bottom:12px}.cards b{display:block;font-size:23px}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:8px 10px;
border-bottom:1px solid #e3e9e9}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}
summary{cursor:pointer}summary:hover{background:#f1f8f6}.row{display:grid;grid-template-columns:2fr 1fr 1fr 1fr 2fr;
gap:8px;padding:10px;border-bottom:1px solid #e3e9e9;min-width:740px}.head,th{background:#ecf3f2;font-weight:600}
.row span:nth-last-child(-n+3){text-align:right}summary span:first-child{color:#006e65;text-decoration:underline}
.pending{color:#63757c}.pass{color:#00765c}.fail{color:#a6361f}.running{color:#2250a8}.unscored{color:#90600e}
article{padding:16px;background:#f6faf8}figure{margin:0;width:150px}img{width:100%;display:block;border-radius:8px}
ul{list-style:none;padding:0;margin:6px 0}.frames{margin-bottom:15px}.note,figcaption{font-size:14px;color:#475f6d}
@media(max-width:700px){header,section{padding:14px}figure{width:41%}.cards b{font-size:18px}}
"""


def _html(root, manifest, data):
    status = data["status"]
    totals = data["totals"]
    search = manifest["search"]
    updated = escape(str(status.get("updated_utc", "No status published")))
    cards = "".join(f'<div><b>{totals[key]}</b>{key.title()}</div>'
                    for key in ("completed", "passed", "failed", "running", "pending", "unscored"))
    groups = ""
    for g in data["groups"]:
        cells = [escape(g["task"]), escape(g["object"]), f'{g["completed"]} / {g["total"]}',
                 g["passed"], g["failed"], _number(g["success_rate"], ".1%"), _number(g["mean_final_error_mm"])]
        groups += "<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"
    attempts = "".join(_attempt(root, r) for r in data["trials"])
    state = escape(status.get("state", "Study snapshot"))
    trial = escape(status.get("trial") or "")
    live = f'<p>{trial} · {status["decision"]} / {status["steps"]} decisions</p>' if trial else ""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Franka study | V-JEPA 2-AC</title>
<style>{STYLE}</style><main><header><small>V-JEPA 2-AC · MUJOCO · {state.upper()}</small>
<h1>Franka visual planning study</h1>
<p>{search["samples"]} candidates × {search["rounds"]} rounds · {search["elites"]} elites ·
Horizon {manifest["planning_horizon"]} · {escape(manifest["score"])}</p>
<div class="cards">{cards}</div><progress value="{totals['completed']}" max="{totals['total']}"></progress>
<p>{totals["completed"]} / {totals["total"]} trials scored · {totals["decisions"]} / {totals["steps"]} decisions recorded ·
{totals["videos_ready"]} video pairs verified</p>{live}
<p>{updated} · Refresh to see the latest saved snapshot.</p>
<nav><a href="results.csv">All attempts CSV</a><a href="results.json">Results JSON</a>
<a href="manifest.json">Study manifest</a><a href="#trials">Trial records ↓</a></nav></header>
<section><h2>Results by task and object</h2>
<p class="note">Rates and means include only scored trials. Each reach layout uses one object.
Carry starts with the object held.</p><div class="scroll"><table>
<thead><tr><th>Task</th><th>Object</th><th>Scored</th><th>Pass</th><th>Fail</th><th>Pass rate</th>
<th>Mean error (mm)</th></tr></thead><tbody>{groups}</tbody></table></div></section>
<section id="trials"><h2>Individual attempts</h2>
<p class="note">Select a trial to inspect physical checks, frames and files. Signed errors are measured minus target.
Reach uses the tool center point (TCP) in XYZ. Grasp uses TCP to initial object XY and requires sustained
two-finger contact and stable relative position. Carry and placement use object to destination XY.</p>
<div class="scroll"><div class="row head"><span>Trial</span><span>Outcome</span><span>Steps</span>
<span>Error (mm)</span><span>ΔX / ΔY / ΔZ (mm)</span></div>{attempts}</div></section></main></html>"""


def write_report(root: Path, manifest: dict):
    """Update a static snapshot without loading candidate logs or decoding video."""
    status_path = root / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    rows = [_trial(root, item, status) for item in manifest["items"]]
    data = dict(status=status, totals=_counts(rows), groups=list(_groups(rows)), trials=rows)
    with (root / "results.csv.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root / "results.csv.tmp").replace(root / "results.csv")
    for filename, contents in [("results.json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
                               ("index.html", _html(root, manifest, data))]:
        temp = root / (filename + ".tmp")
        temp.write_text(contents, encoding="utf-8")
        temp.replace(root / filename)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    write_report(root, json.loads((root / "manifest.json").read_text()))
