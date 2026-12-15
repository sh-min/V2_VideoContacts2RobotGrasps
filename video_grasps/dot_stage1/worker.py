"""Importable recording worker for both stages under multiprocessing spawn."""

from functools import partial
from pathlib import Path

from ..compare import experiments
from ..compare.full import episode, read
from ..files import digest
from . import generate, lift


def group(root, config, job):
    it, hands = job['item'], job['hands']
    stage2 = config['mode'] == 'full'
    method = 'lift' if stage2 else 'dots'
    dest = root / method
    case = it['case']
    source = Path(config['lift_from']) if stage2 else Path(config['batch'])
    if stage2:
        source = source / 'dots'
    elif (dest / case / 'source.json').exists():
        generate.verify_inputs(dest / case)
    for n in hands:
        rel = f'{case}/{n}f'
        if stage2:
            if digest(source / rel / 'result.json') != config['results'][rel]:
                raise ValueError(f'Changed Stage 1 result: {rel}')
            lift.verify(source / rel, read(source / rel / 'result.json'))
        file = dest / rel / 'result.json'
        if file.exists() and experiments.needs_retry(read(file)):
            file.rename(file.with_name('failed_result.json'))
    pairs = episode(
        source,
        dest,
        it,
        {'shared': config['shared_alpha']},
        hands=hands,
        load_demo=partial(lift.prepare, config=config) if stage2 else generate.prepare,
        run_hand=partial(lift.lift if stage2 else generate.generate, config=config),
    )
    for pair in pairs:
        n = pair['fingers']
        folder = dest / case / f'{n}f'
        if experiments.needs_retry(pair):
            raise RuntimeError(f'{folder}/error.log: {pair["error"]}')
        if stage2:
            if (
                pair['stage1_sha256'] != config['results'][f'{case}/{n}f']
                or digest(folder.parent / 'support.json') != pair['support_sha256']
            ):
                raise ValueError('Mixed lift checkpoints')
        else:
            lift.verify(folder, pair)
        pair.update(previous_placed=n in job['previous'], result_sha256=digest(folder / 'result.json'))
    return pairs
