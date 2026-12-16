"""Check deployable notebooks, including source embedding and clean-data gates."""
import ast
from pathlib import Path

import nbformat
import pytest


@pytest.mark.parametrize('name', ['kaggle_audit', 'kaggle_train', 'kaggle_evaluate'])
def test_generated_notebook_is_valid_and_embeds_current_sources(name):
    project = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(project / 'notebooks' / f'{name}.ipynb', as_version=4)
    nbformat.validate(notebook)
    embedded = set()
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type != 'code':
            continue
        tree = ast.parse(cell.source, filename=f'{name}:cell{i}')
        if cell.source.startswith('(SRC / '):
            call = tree.body[0].value
            filename = ast.literal_eval(call.func.value.right)
            source = ast.literal_eval(call.args[0])
            assert source == (project / 'src' / filename).read_text(encoding='utf-8')
            compile(source, filename, 'exec')
            embedded.add(filename)
    assert {'duplicate_review.py', 'prepare_data.py', 'fight_data.py', 'evaluate.py'} <= embedded
    executable = '\n'.join(c.source for c in notebook.cells
                           if c.cell_type == 'code' and not c.source.startswith('(SRC / '))
    if name == 'kaggle_audit':
        assert "'audit'" in executable
        assert "run('train_" not in executable
    elif name == 'kaggle_train':
        assert executable.index("'prepare'") < executable.index("run('train_cnn.py'")
        assert "assert_frame_manifest(DATA / 'crops', clean_splits)" in executable
        assert 'CHECKPOINTS' not in executable
        assert 'FIGHT_REVIEW' in executable
        assert "FIGHT_TEST_POLICY', 'reviewed'" in executable
        assert "'--test-policy', TEST_POLICY" in executable
    else:
        assert "CHECKPOINTS / 'data_review'" in executable
        assert 'assert_frame_equal(original_identity, rebuilt_identity)' in executable
        assert "shutil.copy2(CHECKPOINTS / 'splits.csv', 'splits/splits.csv')" in executable
        assert "provenance.get('test_policy', 'official')" in executable


def test_tuning_notebook_embeds_current_code_and_locks_split_before_validation_selection():
    project = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(project / 'notebooks/kaggle_tune_m3.ipynb', as_version=4)
    nbformat.validate(notebook)
    embedded = set()
    executable = []
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        tree = ast.parse(cell.source)
        if cell.source.startswith('(SRC / '):
            call = tree.body[0].value
            filename = ast.literal_eval(call.func.value.right)
            source = ast.literal_eval(call.args[0])
            assert source == (project / 'src' / filename).read_text(encoding='utf-8')
            compile(source, filename, 'exec')
            embedded.add(filename)
        else:
            executable.append(cell.source)
    code = '\n'.join(executable)
    assert 'tune_m3.py' in embedded
    assert "'--saved-splits', BASELINE / 'splits.csv'" in code
    assert code.index("run('tune_m3.py'") < code.index("run('evaluate.py'")
    assert "'--threshold-strategy', 'accuracy'" in code
    assert "run('train_cnn.py'" not in code and "run('train_yolo_cls.py'" not in code
    assert "from IPython.display import display" in code
    assert "shutil.make_archive('results_m3_tuned'" in code
