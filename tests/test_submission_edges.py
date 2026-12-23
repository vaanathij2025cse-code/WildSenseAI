"""Mission 02 regression checks with tiny synthetic inputs and no pretrained assets."""
import zipfile
from pathlib import Path
import pytest
from backend.engines.ghost_engine import GhostIngestionError, safe_read_zip_csvs, _parse_non_negative_int
from backend.engines.ghost_optimizer import compute_site_priorities, load_optimization_config
from backend.integrations.adaption_client import AdaptionClient, AdaptionAuthError
from tests.test_ghost_population import _make_synthetic_zip


@pytest.mark.parametrize('issue', ['missing','duplicate','ragged','encoding','empty_id','empty_table'])
def test_reject_structural_csv_errors(tmp_path, issue):
    original = _make_synthetic_zip(tmp_path/'source.zip')
    with zipfile.ZipFile(original) as z:
        tables = {n:z.read(n) for n in z.namelist()}
    name = 'reference_occupancy.csv'
    original_rows = tables[name]
    tables[name] = {
        'missing':original_rows.replace(b'occupied',b'other'),
        'duplicate':original_rows.replace(b'wave,occupied',b'wave,wave'),
        'ragged':original_rows + b'SITE-001,SP01,W1,1,unexpected\n',
        'encoding':original_rows+b'\xff',
        'empty_id':original_rows.replace(b'SITE-001',b'  '),
        'empty_table':original_rows.splitlines(keepends=True)[0],
    }[issue]
    bad = tmp_path/'bad.zip'
    with zipfile.ZipFile(bad,'w') as z:
        for n,contents in tables.items():
            z.writestr(n,contents)
    with pytest.raises(GhostIngestionError):
        safe_read_zip_csvs(bad)


@pytest.mark.parametrize('cost',[None,0,-1,float('nan'),float('inf')])
def test_no_assumed_one_unit_field_visit(cost):
    sites = [dict(site_id='A',split='BLIND',region='CENTRAL',audit_cost=cost),
             dict(site_id='B',split='BLIND',region='CENTRAL',audit_cost=2)]
    valid = compute_site_priorities(sites,[],[],[],[],{},load_optimization_config(Path('configs/ghost_optimization.json')))
    assert [s['site_id'] for s in valid]==['B']


def test_event_counts_must_be_integral():
    count,flags = _parse_non_negative_int('1.7','event_count')
    assert count is None and flags
    assert _parse_non_negative_int('2.0','event_count') == (2,[])


def test_missing_key_stops_before_http_initialization(monkeypatch):
    cli = AdaptionClient(api_key=None)
    monkeypatch.setattr(cli, '_client', lambda:pytest.fail('initialized network before checking key'))
    with pytest.raises(AdaptionAuthError):
        cli.get_dataset_status('fixture')


@pytest.mark.parametrize('n',[19,20,21])
def test_official_constraints_not_a_fixed_site_count(n):
    from scripts.check_readiness import valid_plan
    sites = [dict(site_id=str(i), region=('CENTRAL','NORTH','SOUTH')[i%3],
                  split='BLIND',audit_cost=1) for i in range(n)]
    plan = dict(selected_sites=sites, status='optimal',candidate_scope='BLIND',
                total_cost=n,budget=30,validation={'feasible':True})
    assert valid_plan(plan)
    sites[-1]['site_id']='0'
    assert not valid_plan(plan)
    sites[-1]['site_id']='X'
    sites[-1]['audit_cost']=30
    plan['total_cost']=n+29
    assert not valid_plan(plan)
