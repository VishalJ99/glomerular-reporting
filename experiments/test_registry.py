import hashlib
import json
from pathlib import Path
from experiments.registry import main


def test_recovered_zero_shot_counts_ids_and_exact_digests():
    root=Path(__file__).resolve().parents[1]
    registry=json.loads((root/'experiments/registry.json').read_text())
    recovery=json.loads((root/'experiments/zeroshot/config_recovery.json').read_text())
    all_runs=json.loads((root/'experiments/zeroshot/historical_run_hashes.json').read_text())['runs']
    entries=registry['historical_zeroshot_recipes']
    assert len(entries)==len(recovery['recovered'])==67
    assert {row['id'] for row in entries}=={row['run'] for row in recovery['recovered']}
    for row in entries:
        assert hashlib.sha256((root/row['config']).read_bytes()).hexdigest()==row['sha256']
    missing={row['experiment'] for row in registry['unrecovered_configs']}
    assert len(missing)==33
    assert missing=={row['run'] for row in all_runs}-{row['id'] for row in entries}


def test_cli_materializes_exact_recovered_bytes_and_deduplicates_probe_ids(monkeypatch,tmp_path):
    root=Path(__file__).resolve().parents[1]
    registry=json.loads((root/'experiments/registry.json').read_text())
    for selected in [registry['historical_zeroshot_recipes'][0],registry['historical_probe_recipes'][0]]:
        output=tmp_path/'config.json'
        monkeypatch.setattr('sys.argv',['registry','--id',selected['id'],'--output',str(output)])
        main()
        assert hashlib.sha256(output.read_bytes()).hexdigest()==selected['sha256']
