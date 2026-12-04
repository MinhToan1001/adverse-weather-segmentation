"""The repository exposes exactly four workflows; evaluate/report must not train."""
import ast
import json
from pathlib import Path

import pytest
from scripts.notebook_paths import ACTIVE_NOTEBOOKS,ROOT


def test_exactly_four_active_notebooks_and_new_tools_embedded():
    assert {p.name for p in (ROOT/'notebooks').glob('*.ipynb')}==set(ACTIVE_NOTEBOOKS.values())
    import base64,io,zipfile
    for arm,name in ACTIVE_NOTEBOOKS.items():
        nb=json.loads((ROOT/'notebooks'/name).read_text(encoding='utf-8'))
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for text in codes:ast.parse(text)
        assert f'ARM={arm!r}' in codes[0] and 'MODE=' in codes[0]
        expected_mode='evaluate' if arm in ('shade_b2','paired_delta') else 'train_eval'
        assert f'MODE={expected_mode!r}' in codes[0]
        setup=ast.parse(codes[1]);payload=next(n.value.value for n in setup.body
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAYLOAD' for t in n.targets))
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
            assert {'scripts/report_b2_style.py','scripts/export_b2_test.py'}<=set(z.namelist())
            for name in ('scripts/report_b2_style.py','scripts/export_b2_test.py','scripts/evaluate_b2_style.py'):
                assert z.read(name)==(ROOT/name).read_bytes(), 'Regenerate notebooks after changing embedded tools'


@pytest.mark.parametrize('mode',['evaluate','report'])
def test_saved_checkpoint_and_cpu_report_modes_never_train(mode):
    nb=json.loads((ROOT/'notebooks'/ACTIVE_NOTEBOOKS['paired_delta']).read_text(encoding='utf-8'))
    codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    namespace=dict(MODE=mode,run=lambda *a:pytest.fail('Training executed outside train_eval mode'))
    for text in codes:
        if text.startswith("if MODE=='train_eval':"):exec(text,namespace)
