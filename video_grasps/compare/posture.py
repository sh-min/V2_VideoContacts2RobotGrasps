"""Posture-weight diagnostics at command time, before actuator saturation."""
import csv
import json
from collections import defaultdict
from html import escape

import mujoco as mj
import numpy as np

from ..files import save_npz
from ..stage05_lift import LiftCriteria
from .prepare import write_json


DEFAULT_ALPHAS = (0., .05, .1, .25, .5, .75, 1.)
PHASES = ('squeeze', 'lift', 'hold')
EPS = 1e-12


def check_alphas(values):
    if not len(values) or not all(np.isfinite(a) and 0 <= a <= 1 for a in values):
        raise ValueError('Specify finite posture weights between 0 and 1')
    if len(set(values)) != len(values):
        raise ValueError('Each posture weight must be unique')


def cancellation(force, posture):
    """Opposed sign and overlap in N m. A larger opposing term can reverse the net torque."""
    opposed = ((np.sign(force) != np.sign(posture)) &
               (np.abs(force) > EPS) & (np.abs(posture) > EPS))
    return opposed, np.where(opposed, np.minimum(np.abs(force), np.abs(posture)), 0.)


def _ratio(cancelled, force):
    total = np.abs(force).sum()
    return float(100*cancelled.sum()/total) if total > EPS else None


def _rmse(error):
    if not np.isfinite(error).all():
        return None
    return float(np.sqrt(np.mean(np.sum(error**2, axis=-1))))


def _loaded_mean(x):
    finite = np.isfinite(x)
    return float(x[finite].mean()) if finite.any() else None


def _pad_usage(controller, model, data):
    """Normal-load-weighted tangential friction usage for each pad in contact."""
    shear = np.zeros(len(controller.bodies))
    normal = np.zeros_like(shear)
    local = np.empty(6)
    for j, c in enumerate(data.contact):
        if (c.geom1 not in controller.parts and c.geom2 not in controller.parts) or c.dim < 3:
            continue
        other = c.geom2 if c.geom1 in controller.parts else c.geom1
        slot = controller.pads.get(other)
        if slot is None or np.any(c.friction[:2] <= 0):
            continue
        mj.mj_contactForce(model, data, j, local)
        if local[0] > 0:
            shear[slot] += np.linalg.norm(local[1:3]/c.friction[:2])
            normal[slot] += local[0]
    return np.divide(shear, normal, out=np.full_like(normal, np.nan), where=normal > EPS)


class PostureTrace:
    """Collect one sample per issued effort command. There is no final dummy command."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.samples = defaultdict(list)
        self.transmission = None

    def record(self, controller, model, data, force, raw):
        if self.transmission is None:
            self.transmission = np.zeros((model.nu, model.nv))
        # Use the compiled transmission, including the Shadow tendon sums and
        # the single Robotiq drive. Never assume one actuator per joint.
        mj.mju_sparse2dense(self.transmission, data.actuator_moment, data.moment_rownnz,
                            data.moment_rowadr, data.moment_colind)
        moment = self.transmission[np.ix_(controller.act, controller.dofs)]
        posture = self.alpha*raw
        _, _, points, _, rot = controller.feedback
        sample = dict(
            index=controller.recording.index(data.time),
            force_effort=force, raw_posture_effort=raw, posture_effort=posture,
            force_nm=moment.T @ force, posture_nm=moment.T @ posture,
            command_nm=moment.T @ controller.command,
            contact_object_m=(points - data.xpos[controller.obj]) @ rot,
            friction_usage=_pad_usage(controller, model, data))
        for key, value in sample.items():
            self.samples[key].append(value)

    def finish(self, z, row, dst, binding, targets):
        samples = {key: np.asarray(values) for key, values in self.samples.items()}
        i = samples['index']
        # native.npz logs the previous interval at the next observation.
        if not np.array_equal(i+1, np.flatnonzero(z['motor_enabled'])):
            raise ValueError('Effort samples are not aligned with the replay clock')
        request = samples['force_effort'] + samples['posture_effort']
        command = z['motor_command'][i+1]
        if not np.allclose(request, z['motor_request'][i+1], atol=1e-12, rtol=0.):
            raise ValueError('Force and posture components do not reproduce the request')
        force, posture = samples['force_nm'], samples['posture_nm']
        opposed, cancelled = cancellation(force, posture)
        error_mm = 1000*np.linalg.norm(samples['contact_object_m'] - targets, axis=2)
        samples.update(
            time_s=z['time_s'][i], phase=z['phase'][i], alpha=self.alpha,
            joint_names=binding.hand.joint_names, actuator_names=binding.hand.control_names,
            finger_names=z['finger_names'], request_effort=request, command_effort=command,
            applied_effort=z['actuator_effort'][i+1], opposed=opposed, cancelled_nm=cancelled,
            target_world_n=z['target_world_n'][i], tip_world_n=z['tip_world_n'][i],
            pad_load_n=z['tip_load_n'][i], contact_error_mm=error_mm,
            target_moment_nm=z['target_moment_world_nm'][i],
            measured_moment_nm=z['hand_moment_world_nm'][i])
        samples['moment_error_nm'] = samples['measured_moment_nm'] - samples['target_moment_nm']
        save_npz(dst/'posture.npz', samples)
        details = phase_metrics(samples)
        write_json(dst/'phases.json', details)
        for phase, data in details.items():
            row[phase+'_cancel_pct'] = data['cancel_pct']
            row[phase+'_moment_error_nm'] = data['moment_rmse_nm']


def phase_metrics(s):
    result = {}
    threshold = LiftCriteria().contact_threshold_n
    for phase in PHASES:
        mask = s['phase'] == phase
        if not mask.any():
            raise ValueError(f'No commands in {phase}')
        force = s['force_nm'][mask]
        posture = s['posture_nm'][mask]
        cancelled = s['cancelled_nm'][mask]
        times = s['time_s'][mask]
        joints, fingers = [], []
        for j, name in enumerate(s['joint_names']):
            f, p = force[:, j], posture[:, j]
            opp = s['opposed'][mask, j]
            relevant = np.abs(f) > EPS
            joints.append(dict(
                joint=str(name), force_abs_mean_nm=float(np.abs(f).mean()),
                posture_abs_mean_nm=float(np.abs(p).mean()),
                opposed_pct=float(100*opp.sum()/relevant.sum()) if relevant.any() else None,
                cancelled_mean_nm=float(cancelled[:, j].mean()),
                cancel_pct=_ratio(cancelled[:, j], f),
                reversed_frames=int(np.count_nonzero(opp & (np.abs(p) > np.abs(f))))))
        for j, name in enumerate(s['finger_names']):
            target, tip = s['target_world_n'][mask,j], s['tip_world_n'][mask,j]
            loaded = s['pad_load_n'][mask,j] >= threshold
            fingers.append(dict(
                finger=str(name), target_mean_n=float(np.linalg.norm(target, axis=1).mean()),
                measured_mean_n=float(np.linalg.norm(tip, axis=1).mean()),
                rmse_n=_rmse(tip-target), contact_pct=float(100*loaded.mean()),
                first_loaded_s=float(times[loaded][0]) if loaded.any() else None,
                last_loaded_s=float(times[loaded][-1]) if loaded.any() else None,
                contact_error_mm=_loaded_mean(s['contact_error_mm'][mask,j][loaded]),
                friction_usage=_loaded_mean(s['friction_usage'][mask,j][loaded])))
        result[phase] = dict(
            joint=joints, finger=fingers, cancel_pct=_ratio(cancelled, force),
            moment_rmse_nm=_rmse(s['moment_error_nm'][mask]))
    return result


def _csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    """Weight each successful dot reference equally, including failed hand lifts."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['physics_ms'], row['alpha']].append(row)
    output = []
    for (ms, alpha), group in groups.items():
        eligible = [r for r in group if r['dot'] and r['reference'] == 'dot_success']
        count = len(eligible)
        success = sum(r['physical_success'] for r in eligible)
        summary = dict(physics_ms=ms, alpha=alpha, eligible=count, excluded=len(group)-count,
                       success=success, success_pct=100*success/count if count else None,
                       strict=sum(r['strict_success'] for r in eligible))
        for key in ('lift_tip_rmse_n', 'force_rmse_n', 'lift_moment_error_nm',
                    'lift_all_pct', 'squeeze_cancel_pct', 'lift_cancel_pct', 'hold_cancel_pct'):
            values = [r[key] for r in eligible if r[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
        output.append(summary)
    return output


def _fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def publish_sweep(out, rows):
    totals = aggregate(rows)
    _csv(out/'alpha.csv', totals)
    joint_rows, finger_rows, cards = [], [], []
    for row in rows:
        path = (out/row['trace']).parent
        details = json.loads((path/'phases.json').read_text())
        keys = {key: row[key] for key in ('case', 'fingers', 'physics_ms', 'alpha', 'dot',
                                          'physical_success', 'strict_success')}
        for phase, data in details.items():
            joint_rows.extend(dict(keys, phase=phase, **x) for x in data['joint'])
            finger_rows.extend(dict(keys, phase=phase, **x) for x in data['finger'])
        label = '성공' if row['physical_success'] else '실패'
        css = 'ok' if row['physical_success'] else 'fail'
        if not row['dot']:
            label, css = '집계 제외', 'skip'
        link = escape((path/'posture.npz').relative_to(out).as_posix())
        cells = ''.join(f'<td>{_fmt(row[p+"_cancel_pct"], 1)}</td>' for p in PHASES)
        cards.append(f"""<tr><td>{escape(row['case'])} · {row['fingers']}지</td>
        <td>{row['physics_ms']:g}</td><td>{row['alpha']:g}</td><td class="{css}">{label}</td>
        <td>{_fmt(row['final_cm'])}</td><td>{_fmt(row['final_hold_s'])}</td>
        <td>{_fmt(row['lift_tip_rmse_n'])}</td><td>{_fmt(row['lift_moment_error_nm'],5)}</td>
        {cells}<td><a href="{link}">NPZ</a></td></tr>""")
    _csv(out/'joints.csv', joint_rows)
    _csv(out/'fingers.csv', finger_rows)
    scores = []
    for r in totals:
        value = f"{r['success']} / {r['eligible']}" if r['eligible'] else '—'
        print(f"{r['physics_ms']:g} ms  alpha={r['alpha']:g}  {value}  "
              f"tip RMSE {_fmt(r['lift_tip_rmse_n'])} N  "
              f"lift cancellation {_fmt(r['lift_cancel_pct'], 1)}%")
        scores.append(f"""<tr><td>{r['physics_ms']:g}</td><td>{r['alpha']:g}</td>
        <td>{value}</td><td>{r['strict']}</td><td>{_fmt(r['lift_tip_rmse_n'])}</td>
        <td>{_fmt(r['force_rmse_n'])}</td><td>{_fmt(r['lift_moment_error_nm'],5)}</td>
        <td>{_fmt(r['lift_all_pct'],1)}</td><td>{_fmt(r['lift_cancel_pct'],1)}</td></tr>""")
    html = """<!doctype html><html lang="ko"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>자세 토크 가중치 비교</title><style>
    body{margin:3vw auto;padding:0 2vw;max-width:1350px;background:#f3f6fa;color:#16304a;
    font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all}
    section{overflow:auto;max-height:70vh;background:white;border:1px solid #dfe7ef;border-radius:10px}
    table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right}
    td,th{padding:7px 12px;border-bottom:1px solid #e5edf4}
    th{background:#e4edf5;position:sticky;top:0}tr:hover{background:#f2f8fc}
    .ok{color:#08714f}.fail{color:#ad351d}.skip{color:#78624b}a{color:#215e94}
    </style><h1>자세 토크 가중치 비교</h1>
    <p>α가 0이면 직접 토크만 사용하고 1이면 기존 자세 복원과 감쇠를 모두 적용합니다.
    성공한 dot 기록만 집계하고, 로봇손 인양에 실패한 경우도 평균 오차에 포함합니다.</p>
    <p><a href="alpha.csv">가중치별 집계</a> · <a href="summary.csv">전체 조건</a> ·
    <a href="joints.csv">관절별 상쇄</a> · <a href="fingers.csv">손끝별 접촉과 마찰</a></p>
    <section><table><thead><tr><th>간격 ms</th><th>α</th><th>인양</th><th>엄격 통과 수</th>
    <th>손끝 RMSE N</th><th>합력 RMSE N</th><th>모멘트 RMSE N·m</th>
    <th>동시 접촉 %</th><th>인양 중 상쇄 %</th></tr></thead><tbody>""" + ''.join(scores) + """
    </tbody></table></section><h2>조합별 결과</h2>
    <p>손끝과 모멘트 오차는 인양 구간 기준입니다. 상쇄율은 힘 추종 토크의 절댓값 합 중
    반대 방향의 자세 토크로 상쇄된 비율입니다. 구동기 출력 제한은 적용 전후 값을 따로 저장합니다.
    상쇄율만으로 실패 원인을 확정할 수 없습니다.</p>
    <section><table><thead><tr><th>물체 · 손</th><th>간격 ms</th><th>α</th><th>인양</th>
    <th>최종 cm</th><th>유지 s</th><th>손끝 RMSE N</th><th>모멘트 RMSE N·m</th>
    <th>조임 상쇄 %</th><th>인양 상쇄 %</th><th>유지 상쇄 %</th><th>기록</th>
    </tr></thead><tbody>""" + ''.join(cards) + '</tbody></table></section></html>'
    (out/'index.html').write_text(html, encoding='utf-8')
    print(out/'index.html')
