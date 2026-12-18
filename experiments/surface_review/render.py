"""Render measured object poses and contact loads. No physics steps or new trials."""

import csv
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyze import OUT, SOURCE, get_case

CASES = [
    ("apple/1", 2, "회전하며 지정점 이탈", 15, "0.834초에 지정점 판정이 끊기고 1.428초에 탁자에 닿음"),
    (
        "blue_vase/0",
        3,
        "최고점에서 유지 중 낙하",
        15,
        "9.56 cm까지 든 뒤 1.348초에 접촉력이 기준 아래로 감소",
    ),
    ("baby_beaker/4", 4, "접촉 손실 후 기울어짐", -36, "1.088초부터 접촉 조건을 잃고 1.672초에 탁자로 복귀"),
    ("frog_cup/2", 5, "상승 도중 이른 낙하", -25, "0.118초에 접촉 조건을 잃고 4.81 cm까지 오른 뒤 낙하"),
    (
        "blue_vase/0",
        4,
        "높이를 유지해도 판정 실패",
        0,
        "최종 높이는 9.58 cm지만 마지막 0.4초 동안 지정점 접촉이 불완전",
    ),
    (
        "coffee_tin/2",
        2,
        "압착 종료 시 지정점 이탈",
        12,
        "판정 순간 양쪽에 힘이 있지만 오른쪽 접촉 중심이 지정점에서 8 mm 초과",
    ),
]
W, H = 778, 494
INK, PALE, TEAL, RED, AMBER = "#101b32", "#aabdd4", "#34e0b2", "#ff796e", "#ffcc69"
WHITE = "#f6f9ff"
FPS = 24


@lru_cache(None)
def font(size, latin=False):
    filename = "dejavu/DejaVuSans-Bold.ttf" if latin else "nanum/NanumBarunGothicBold.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/" + filename, size)


def format_vec(v):
    return " ".join(map(str, v))


def scene(row, data, az):
    path = SOURCE / Path(row["traces"]).parts[0] / "_prepared" / row["case"] / (row["fingers"] + "f")
    node = ElementTree.parse(path / "scene.xml").find("./asset/mesh[@name='object_surface']")
    v = np.fromstring(node.get("vertex"), sep=" ").reshape(-1, 3)
    yaw = np.deg2rad(az)
    x = np.array([np.cos(yaw), np.sin(yaw), 0])
    e = np.deg2rad(16)
    y = np.array([-np.sin(yaw) * np.sin(e), np.cos(yaw) * np.sin(e), np.cos(e)])
    projection = np.stack([x, y]).T
    sample = v[:: max(1, len(v) // 800)]
    verts = sample @ data["rotation"][::20].transpose(0, 2, 1) + data["position"][::20, None]
    xy = np.concatenate((verts.reshape(-1, 3), data["goals"].reshape(-1, 3))) @ projection
    extent = np.ptp(xy, axis=0)
    span = max(extent[0] * H / W, extent[1], 0.14) * 1.20
    origin = data["position"][375].copy().astype(float)
    origin += projection @ ((xy.max(axis=0) + xy.min(axis=0)) / 2 - origin @ projection)
    cam = origin + np.cross(x, y) * 0.85
    xml = f"""<mujoco>
    <visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="1536" offsamples="4"/>
    <headlight ambient=".36 .39 .45" diffuse=".45 .46 .48" specular=".13 .12 .10"/>
    <map znear=".001" zfar="100"/></visual>
    <asset>{ElementTree.tostring(node, encoding="unicode")}
    <texture name="grid" type="2d" builtin="checker" width="128" height="128" rgb1=".83 .87 .91" rgb2=".77 .81 .86"/>
    <material name="table" texture="grid" texrepeat="10 10" texuniform="true" specular="0"/>
    </asset><worldbody>
    <camera name="review" orthographic="true" pos="{format_vec(cam)}" xyaxes="{format_vec(x)} {format_vec(y)}" fovy="{span}"/>
    <light pos="{format_vec(origin + [-0.24, -0.2, 0.4])}" dir=".35 .2 -1" directional="true" diffuse=".62 .6 .56" specular=".28 .3 .33"/>
    <geom type="plane" size="0 0 .1" material="table"/>
    <body mocap="true" name="tracked">
    <geom type="mesh" mesh="object_surface" rgba=".22 .50 .72 1" contype="0" conaffinity="0"/></body>
    </worldbody></mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)

    def pixels(points):
        return (
            (points - origin) @ projection * np.array([1, -1]) * (H / span) + np.array([W, H]) / 2 + [28, 98]
        )

    return m, d, pixels


def render(index, preview=False):
    name, n, title, az, desc = CASES[index]
    with (OUT / "diagnostics.csv").open(encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["case"] == name and int(r["fingers"]) == n)
    data = get_case(row)
    m, d, project = scene(row, data, az)
    clip = OUT / f"{index + 1:02}_{name.replace('/', '_')}_{n}f.mp4"
    renderer = mj.Renderer(m, height=H, width=W)
    base = Image.new("RGB", (1280, 720), INK)
    b = ImageDraw.Draw(base)
    b.rounded_rectangle((826, 98, 1252, 592), 16, fill="#1e304b")

    def label(draw, x, y, text, sz=19, color=WHITE, anchor="la", latin=False):
        draw.text((x, y), text, fill=color, font=font(sz, latin), anchor=anchor)

    label(b, 28, 20, f"G   /   DOT LIFT     {index + 1:02}    •    {name}    /    {n}F", 20, TEAL, latin=True)
    label(b, 28, 53, title, 30)
    label(b, 1250, 25, "저장 궤적 재생    /    약 0.33배속", 19, PALE, "ra")
    label(b, 1250, 57, "번호는 DOT 목표 위치입니다. 실제 중심 궤적은 저장되지 않았습니다.", 16, PALE, "ra")
    label(b, 850, 118, "상승 기준 시간" if data["lift"] else "판정 기준 시간", 17, PALE)
    label(b, 1053, 118, "물체 높이", 17, PALE)
    label(b, 850, 202, "지정점 접촉", 18)
    label(b, 1230, 202, "법선력", 17, PALE, "ra")
    for i, tip in enumerate(data["names"]):
        label(b, 883, 244 + i * 36, tip, 16, WHITE, latin=True)
    label(b, 850, 433, "물체 높이  /  cm", 16, PALE)
    x0, x1 = 874, 1223
    time = data["time"] - 0.75
    xmax = 1.85 if data["lift"] else 0.23

    def graph(t, h):
        return int(x0 + (x1 - x0) * (t + 0.75) / (xmax + 0.75)), int(557 - 8.6 * np.clip(h, -0.5, 11.5))

    for value in (0, 3, 8):
        _, y = graph(0, value)
        b.line((x0, y, x1, y), fill="#496482")
        label(b, x0 - 10, y, str(value), 13, PALE, "rm", True)
    b.line([graph(t, h) for t, h in zip(time, data["height"]) if t <= xmax], fill=TEAL, width=3)
    tx = graph(0, 0)[0]
    b.line((tx, 463, tx, 561), fill=PALE, width=1)
    label(b, tx, 568, "상승 시작" if data["lift"] else "판정", 14, PALE, "ma")
    for x, color, txt in [
        (30, TEAL, "지정점 유효"),
        (220, AMBER, "힘은 있으나 8 mm 이탈"),
        (499, RED, "법선력 0.05 N 미만"),
    ]:
        b.ellipse((x, 616, x + 16, 632), fill=color)
        label(b, x + 26, 614, txt, 18)
    label(b, 1250, 613, "실측 물체 자세  ·  접촉력  ·  높이", 18, PALE, "ra")
    label(b, 28, 660, desc, 24)
    b.line((28, 642, 1252, 642), fill="#344760")
    frames = np.rint(np.arange(0, xmax + 0.75, 1 / (3 * FPS)) / 0.002).astype(int)
    if preview:
        frames = [375 if not data["lift"] else 805]
    else:
        enc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1280x720",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "fast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(clip),
            ],
            stdin=subprocess.PIPE,
        )
        frames = np.sort(np.r_[frames, 375])
    for t in frames:
        img = base.copy()
        draw = ImageDraw.Draw(img)
        d.mocap_pos[0] = data["position"][t]
        mj.mju_mat2Quat(d.mocap_quat[0], data["rotation"][t].astype(float).ravel())
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera="review")
        img.paste(Image.fromarray(renderer.render()), (28, 98))
        h = data["height"][t]
        label(draw, 849, 143, f"{time[t]:+.3f} s", 25, WHITE, latin=True)
        label(draw, 1053, 143, f"{max(0, h):.2f} cm", 25, TEAL, latin=True)
        statuses = data["matched"][t] >= 0.05
        label(draw, 972, 200, f"{statuses.sum()}/{n}", 19, TEAL if statuses.all() else AMBER, latin=True)
        phase = (
            "초기화"
            if t <= 150
            else "압착"
            if t < 375
            else "판정"
            if t == 375
            else ("상승" if t <= 875 else "유지")
            if data["lift"]
            else "상승 미개시"
        )
        draw.rounded_rectangle((45, 115, 199, 153), 9, fill=INK)
        label(draw, 122, 134, phase, 18, WHITE, "mm")
        for i, (px, py) in enumerate(project(data["goals"][t])):
            force = data["normal"][t, i]
            color = TEAL if statuses[i] else RED if force < 0.05 else AMBER
            text = "유효" if statuses[i] else "이탈" if force >= 0.05 else "힘 부족"
            my = 250 + i * 36
            for cx, cy in [(px, py), (860, my)]:
                draw.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=color, outline=INK, width=2)
                label(draw, cx, cy, str(i + 1), 14, INK, "mm", True)
            label(draw, 1052, my, text, 16, color, "mm")
            label(draw, 1230, my, f"{force:.2f} N", 17, WHITE, "rm", True)
        gx, gy = graph(time[t], h)
        draw.line((gx, 460, gx, 561), fill=WHITE, width=2)
        draw.ellipse((gx - 5, gy - 5, gx + 5, gy + 5), fill=WHITE)
        if preview:
            img.save(clip.with_suffix(".jpg"), quality=91)
        else:
            repeats = 20 if t == 375 and not data["lift"] else 12 if t == frames[-1] else 1
            enc.stdin.write(img.tobytes() * repeats)
    renderer.close()
    if not preview:
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    print(clip, flush=True)


def main():
    for i in range(len(CASES)):
        if "--one" not in sys.argv or i == int(sys.argv[-1]):
            render(i, "--preview" in sys.argv)


if __name__ == "__main__":
    main()
