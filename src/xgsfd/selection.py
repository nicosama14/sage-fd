"""Two-stage official selection; consumes validation metadata only."""
TOLERANCE = 1e-12
TEMPLATES = ['G', 'B2', 'B4', 'C1', 'C2', 'L2', 'L4']


def baseline_select(rows):
    if not rows:
        raise ValueError('Empty baseline pool')
    best = max(r['VAL_worst'] for r in rows)
    return min((r for r in rows if r['VAL_worst'] >= best-TOLERANCE), key=lambda r: (
        -r['VAL'], r['dimension'], r['neural_dependency'], r['VAL_max_logloss'], r['C'],
        TEMPLATES.index(r['template']), r['selected_channels'], r['channel_intervals'],
        [1732, 1733, 1734].index(r['seed']) if r['seed'] in [1732, 1733, 1734] else -1))


def extend(incumbent, candidates):
    """Strict improvement, no nominal-VAL loss, no dimension/channel increase.

    For unmeasured local stress, nominal VAL is only an upper bound on the
    minimum. It can reject a candidate; it can never certify its acceptance.
    Full-coverage partitions retain one nominal case by the declared protocol.
    """
    admissible, rejected, unresolved = [], [], []
    for row in candidates:
        if row['family'] != 'micro5':
            raise ValueError('Extension candidates must use micro5')
        if (row['dimension'] > incumbent['dimension'] or
                len(row['selected_channels']) > len(incumbent['selected_channels'])):
            rejected.append(dict(id=row['id'], reason='budget'))
            continue
        if row['VAL'] <= incumbent['VAL_worst']+TOLERANCE or row['VAL'] < incumbent['VAL']-TOLERANCE:
            rejected.append(dict(id=row['id'], reason='nominal_upper_bound_or_nominal_loss'))
            continue
        worst = row.get('VAL_worst')
        if worst is None and row['mode'] == 'narrow_positive':
            unresolved.append(row['id'])
            continue
        worst = row['VAL'] if worst is None else worst
        if worst > incumbent['VAL_worst']+TOLERANCE:
            admissible.append(dict(row, VAL_worst=worst))
        else:
            rejected.append(dict(id=row['id'], reason='no_strict_improvement'))
    if unresolved:
        raise ValueError(f'Local candidates need their own frozen-case VAL evaluation: {unresolved}')
    if not admissible:
        return incumbent, dict(replaced=False, rejected=rejected, admissible=0)
    best = max(r['VAL_worst'] for r in admissible)
    candidates = [r for r in admissible if r['VAL_worst'] >= best-TOLERANCE]
    winner = min(candidates, key=lambda r: (-r['VAL'], r['dimension'], r['VAL_balanced_logloss'],
                                          r['C'], r['mode'], r['seed'], r['channel_intervals']))
    return winner, dict(replaced=True, rejected=rejected, admissible=len(admissible))


def select_all(catalog):
    selections, audit = {}, {}
    for dataset, pools in catalog['datasets'].items():
        rows = pools['baseline'] + pools['extension']
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError(f'{dataset}: candidate identifiers must be unique')
        incumbent = baseline_select(pools['baseline'])
        winner, decision = extend(incumbent, pools['extension'])
        selections[dataset] = winner
        audit[dataset] = dict(incumbent=incumbent['id'], selected=winner['id'], **decision)
    return dict(selections=selections, audit=audit, selection_input='TRAIN/VAL only',
                rule_origin='Retrospective extension of frozen research; historically exposed TEST')
