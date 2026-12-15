"""Synchronized MuJoCo replay, CSV, and a standalone local HTML comparison."""
import csv
import html
import json
import subprocess

import mujoco as mj
import numpy as np

from ..stage05_lift import DotScene

WIDTH, HEIGHT, FPS = 512, 448, 25
COLORS = [(1,.33,.12), (.02,.59,.88), (.22,.8,.36), (.9,.55,.05), (.68,.35,1.)]
LABELS = {'dot_success':'성공한 DOT 기록', 'failed_dot_diagnostic':'DOT 실패 기록 · 진단',
          'command_only_diagnostic':'법선 명령만 사용 · 진단'}


def illuminate(scene):
    """Use the same elevated light on both sides to show lift above the table."""
    light = scene.lights[scene.nlight]
    light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    light.castshadow = True
    light.pos[:] = [.25, -.2, .65]
    light.dir[:] = [-.36, .48, -.8]
    light.diffuse[:] = .44
    light.specular[:] = .1
    light.attenuation[:] = [1., 0., 0.]
    scene.nlight += 1


def video(folder, demo, count):
    scene = folder/'scene.xml'
    dot = DotScene(scene, radius_m=.004, mass_kg=.035, force_limit_n=5., friction=[.8]*count)
    robot = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(robot)
    with np.load(folder/'dot/episode.npz') as z, np.load(folder/'native.npz') as h:
        poses, joints, indices, times = z['qpos'], h['qpos'], h['dot_sample'], h['time_s']
    for i in range(count):
        dot.model.geom(f'tip_{i}').rgba[:] = [*COLORS[i],1.]
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = demo.center + [0,0,.07]
    camera.azimuth, camera.elevation, camera.distance = 72, -28, .48
    rgb = {'apple':[.87,.17,.09], 'lemon':[.98,.73,.08], 'cactus2':[.26,.70,.43]}[demo.folder.name]
    for m in (dot.model, robot):
        m.geom('object_visual').rgba[:] = [*rgb,1.]
        m.geom('support_surface').rgba[:] = [.55,.61,.68,1.]
        m.vis.headlight.ambient[:] = .46
        m.vis.headlight.diffuse[:] = .52
        m.vis.quality.offsamples = 2
        m.vis.quality.shadowsize = 1024
        m.vis.map.shadowscale = 1.
        m.vis.map.shadowclip = .5/m.stat.extent
    title = {2:'Robotiq 2F-85',3:'Allegro Hand V5 3F',4:'LEAP Hand',5:'Shadow Hand'}[count]
    vf = ('pad=iw:ih+42:0:42:color=0x122133,'
          'drawtext=text=DOT:fontsize=20:fontcolor=0x58d7cf:x=18:y=11,'
          f"drawtext=text='{title}':fontsize=20:fontcolor=white:x={WIDTH+18}:y=11,"
          f'drawbox=x={WIDTH-1}:y=0:w=2:h=ih:color=0x122133:t=fill')
    cmd = ['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{WIDTH*2}x{HEIGHT}','-r',str(FPS),'-i','pipe:0','-vf',vf,'-an','-c:v','libx264',
           '-threads','3','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/'comparison.mp4')]
    with mj.Renderer(dot.model, HEIGHT, WIDTH) as left, mj.Renderer(robot, HEIGHT, WIDTH) as right:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for t in np.arange(0.,times[-1]+1e-7,1/FPS):
                k = int(np.argmin(abs(times-t)))
                dot.data.qpos[:] = poses[indices[k]]
                data.qpos[:] = joints[k]
                mj.mj_forward(dot.model, dot.data)
                mj.mj_forward(robot, data)
                left.update_scene(dot.data, camera=camera)
                right.update_scene(data, camera=camera)
                illuminate(left.scene)
                illuminate(right.scene)
                encoder.stdin.write(np.hstack((left.render(), right.render())).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('ffmpeg could not encode comparison.mp4')


def publish(root, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root/'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
    cards = []
    for row in rows:
        path = row['folder']
        title = f"{row['object']} / {row['episode']}  ·  {row['fingers']}지  {row['hand']}"
        if 'error' in row:
            cards.append(f"<article><h2>{title}</h2><p>{html.escape(row['error'])}</p></article>")
            continue
        clip = (f'<video preload="metadata" controls muted loop src="{path}/comparison.mp4"></video>'
                if row.get('video') else '<p>영상 없음</p>')
        metrics = [('DOT 인양', 'dot_success'), ('손 인양', 'physical_success'), ('엄격 판정', 'strict_success'),
                   ('손 최대 상승량 (cm)', 'peak_cm'), ('종료 시 연속 유지 (s)', 'final_hold_s'),
                   ('모든 패드 동시 접촉률', 'all_pad_fraction'), ('합력 RMSE (N)', 'force_rmse_n'),
                   ('토크 RMSE (N·m)', 'moment_rmse_nm'), ('손과 물체 최대 겹침 (mm)', 'max_overlap_mm'),
                   ('패드 목표 최대 오차 (mm)', 'fit_max_mm'), ('자세 보정 목표 (N)', 'target_up_n'),
                   ('손 실측 상향력 (N)', 'hand_up_n'), ('DOT 실측 상향력 (N)', 'dot_up_n')]
        def fmt(k):
            value = row[k]
            if isinstance(value,bool):
                return '성공' if value else '실패'
            if value is None:
                return '—'
            return f'{value:.1%}' if k=='all_pad_fraction' else f'{value:.4g}'
        stats = ''.join(f'<div>{k}<b>{fmt(field)}</b></div>' for k,field in metrics)
        with np.load(root/path/'native.npz') as z:
            lift = np.flatnonzero(z['phase']=='lift')[0]
            ref = z['target_world_n'][:,:,2].sum(1)
            measured = z['hand_force_world_n'][:,2]
            times = z['time_s']
            curve = np.column_stack([times,ref,measured]).round(4).tolist()
        graph = f'<canvas data-points="{json.dumps(curve)}" data-lift="{times[lift]}"></canvas>'
        cards.append(f"""<article><h2>{title}</h2><p>{LABELS[row['reference']]}</p>{clip}
        <p><span>● 목표</span>　<strong>● 손 실측</strong>　물체에 전달된 상향력 (N)　│ 인양 시작</p>{graph}
        <section>{stats}</section><p><a href="{path}/native.json">손 판정</a>  ·
        <a href="{path}/dot/summary.json">DOT 판정</a></p></article>""")
    page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>HRDexDB · 파지 비교</title><style>
body{background:#eff3f7;color:#152d43;font:15px system-ui;margin:3vw auto;width:94%;max-width:1680px}
h1{letter-spacing:-.04em}h2{font-size:19px;margin:0}a,span{color:#067b78}strong{color:#b14b27}
main{display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(min(100%,590px),1fr))}
article{background:white;padding:20px;border-radius:14px;min-width:0}
video,canvas{width:100%;display:block}canvas{height:145px}section{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;font-size:13px}
b{display:block;font-size:18px}p{line-height:1.6;color:#4a6175}@media(max-width:690px){section{grid-template-columns:1fr 1fr}}
</style><h1>HRDexDB · DOT과 로봇 손 인양 비교</h1>
<p>왼쪽은 가상 손끝, 오른쪽은 로봇 손입니다. 손을 닫는 동안 DOT 영상은 조임 직전에서 대기합니다.
조임부터 두 기록의 시간을 맞췄습니다. 목표 힘은 손 실험에서 측정한 물체 방향에 맞춰 회전시킨 값입니다. 힘과 토크의 오차, 평균 상향력과 동시 접촉률은 인양 구간 기준입니다.
진단 사례는 성공한 DOT 힘의 전달 평가에서 제외합니다. <a href="summary.csv">CSV 다운로드</a></p>
<main>""" + ''.join(cards) + """</main><script>
for(const canvas of document.querySelectorAll('canvas')){
 const pts=JSON.parse(canvas.dataset.points), v=canvas.parentNode.querySelector('video');
 const draw=()=>{
 const w=canvas.clientWidth,h=145,d=window.devicePixelRatio||1;
 canvas.width=w*d;canvas.height=h*d;
 const c=canvas.getContext('2d');c.scale(d,d);c.font='12px system-ui';
 const vals=pts.flatMap(p=>p.slice(1)),lo=Math.min(-1,Math.floor(Math.min(...vals))),hi=Math.max(3,Math.ceil(Math.max(...vals)));
 const x=t=>38+(w-56)*t/pts.at(-1)[0],y=f=>h-24-(h-35)*(f-lo)/(hi-lo);
 c.fillStyle='#577186';
 for(let k=lo;k<=hi;k+=Math.ceil((hi-lo)/5)){c.fillText(k,10,y(k)+4);c.fillStyle='#dbe3ec';c.fillRect(35,y(k),w-48,1);c.fillStyle='#577186'}
 for(let k=0;k<=3;k++)c.fillText(k+' s',x(k)-6,h-4);
 c.fillRect(x(+canvas.dataset.lift),10,1,h-34);
 for(const i of [1,2]){c.strokeStyle=i===1?'#067b78':'#cf6132';c.lineWidth=1.7;c.beginPath();
 for(const p of pts)c.lineTo(x(p[0]),y(p[i]));c.stroke()}
 if(v){c.fillStyle='#1d2e42';c.fillRect(x(v.currentTime),9,2,h-32)}
 };
 if(v)v.addEventListener('timeupdate',draw);
 new ResizeObserver(draw).observe(canvas);draw()
}
</script></html>"""
    (root/'index.html').write_text(page, encoding='utf-8')
