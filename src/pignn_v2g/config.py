from pathlib import Path
import hashlib, json

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def load_config(path):
    path=Path(path); cfg=json.loads(path.read_text(encoding='utf-8'))
    c=cfg['central_configuration']; b=cfg['battery']; m=cfg['model']; co=b['coefficients']
    m=cfg['model']['proposed_unapproved_hyperparameters']
    checks={
      'provisional_only': 'NOT SCIENTIFICALLY APPROVED' in cfg['status'],
      'node_count_453':c['graph_nodes']==453, 'edge_count_1504':c['static_directed_edges']==1504,
      'window_96':c['intervals_per_window']==96, 'resolution_15min':c['dispatch_minutes']==15,
      'positive_capacity':b['battery_capacity_kWh']>0,
      'soc_order':0<=b['soc']['minimum']<=b['soc']['initial']<=b['soc']['maximum']<=1,
      'departure_bounded':b['soc']['minimum']<=b['soc']['departure_target']<=b['soc']['maximum'],
      'paired_deg3': all(k in co for k in ('k1','beta','k2_per_C','k3_fractional_SOH_per_hour','k4_per_C','T_ref_C')),
      'nonnegative_degradation_coeffs':all(co[k]>=0 for k in ('k1','beta','k2_per_C','k3_fractional_SOH_per_hour','k4_per_C')),
      'model_architecture':m.get('graph_layers')==3 and m.get('attention_heads')==4 and m.get('hidden_dimension')==128,
      'weights_present':bool(cfg['model'].get('objective_weight_proposal',{}).get('full_proposed_vector')) and bool(cfg['model'].get('physics_loss_weights')),
    }
    if not all(checks.values()): raise ValueError(f'Invalid technical configuration: {checks}')
    return cfg, {'path':str(path),'sha256':sha256(path),'checks':checks}
