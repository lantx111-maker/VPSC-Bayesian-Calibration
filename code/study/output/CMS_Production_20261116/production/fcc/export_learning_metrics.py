#!/usr/bin/env python3
from run_fcc import *
import csv


def run():
    rows=[]
    for noise in [20261116,20261117]:
        base=HERE/f'noise_{noise}'
        for sf in sorted(base.glob('design_*/*/training_summary.json')):
            s=json.loads(sf.read_text());out=sf.parent
            metrics=json.loads((out/'native_reference_metrics.json').read_text())
            original_queries=json.loads((out/'acquisition.json').read_text())
            replay=json.loads((out/'decision_cost_replay/training_summary.json').read_text())
            replay_queries=json.loads((out/'decision_cost_replay/acquisition.json').read_text())
            for checkpoint,m in enumerate(metrics):
                if checkpoint==0:
                    py=replay['pilot_checkpoint']['python_cpu_seconds'];cost=replay['pilot_checkpoint']['cost']
                else:
                    py=replay_queries[checkpoint-1]['cumulative_python_cpu_seconds'];cost=replay_queries[checkpoint-1]['cost_snapshot']
                counts={t['name']:sum(q['task']==t['name'] for q in original_queries[:checkpoint]) for t in config()['case']['tasks'] if t['role']=='calibration'}
                row={'material':'fcc','noise_seed':noise,'design_seed':s['seed'],'strategy':s['strategy'],'additional_histories':checkpoint,
                     'KL_reference_to_surrogate':m['KL_native_to_GPmean'],'KL_surrogate_to_reference':m['KL_GPmean_to_native'],
                     'KL_reference_to_surrogate_MCSE':m.get('KL_native_to_GPmean_MCSE_delta'),
                     'KL_surrogate_to_reference_MCSE':m.get('KL_GPmean_to_native_MCSE_delta'),'KL_reliable':m['KL_reliable'],
                     'native_posterior_centered_log_error_risk':m.get('native_posterior_centered_log_error_risk'),
                     'native_posterior_centered_log_error_risk_MCSE':m.get('native_posterior_centered_log_error_risk_MCSE_delta'),
                     'native_posterior_centered_log_error_risk_reliable':m.get('native_posterior_centered_log_error_risk_reliable'),
                     'max_mean_bias_posterior_SD':m['max_abs_mean_standardised'],'covariance_standardised_Frobenius':m['covariance_standardised_frobenius'],
                     'quantile_standardised_max':m['quantile_standardised_max'],'surrogate_IS_ESS':m['surrogate_IS_ess'],'reference_IS_ESS':m['reference_IS_ess'],
                     'task_queries':json.dumps(counts,sort_keys=True),'task_sequence':json.dumps([q['task'] for q in original_queries[:checkpoint]]),
                     'native_cold_CPU_seconds':cost['native_cost_seconds_cold'],'python_CPU_seconds':py,
                     'cold_total_CPU_seconds':cost['native_cost_seconds_cold']+py,
                     'python_CPU_source':'measured_decision_replay_no_native_calls','original_final_python_CPU_seconds':s['python_cpu_seconds'],
                     'source_metrics':str(out/'native_reference_metrics.json'),'source_training':str(sf),'source_cost_replay':str(out/'decision_cost_replay/verification.json')}
                rows.append(row)
    if len(rows)!=520:raise RuntimeError(f'Expected40controlsx13checkpoints, got{len(rows)}')
    temporary=HERE/'learning_metrics.csv.tmp'
    with temporary.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temporary.replace(HERE/'learning_metrics.csv')
    save_json(HERE/'learning_metrics_manifest.json',{'rows':len(rows),'runs':40,'checkpoints_per_run':13,
        'native_costs':'Historical measured native process user+sys CPU for the actual complete-history content addresses; pilots cold-charged in each deployment.',
        'python_costs':'Original FCC checkpoint Python clocks were absent. These are measured cost-only decision replays of full acquisition computations at the recorded decisions. Native calls are forbidden, and final frozen GP arrays are verified bitwise equal. Original final CPU totals remain separate.',
        'reference_validation_cost_included':False,'generating_coordinates_used_by_inference':False,'source_script':str(Path(__file__).resolve())})
    print('Exported520FCClearning metric rows',flush=True)

if __name__=='__main__':run()
