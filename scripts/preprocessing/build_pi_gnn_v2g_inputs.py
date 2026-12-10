import os
from pathlib import Path
import pandas as pd

# Input/output paths are resolved relative to PIGNN_V2G_ROOT or the repository checkout.
ROOT = Path(Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])))
CLEAN = ROOT / '10_Cleaned_Data'
GRID = CLEAN / 'CAISO_2025_Validated_5min.csv'
PRICE = CLEAN / 'CAISO_FMM_2025_Validated_Prices.csv'
EV = CLEAN / 'ACN_Caltech_2020_Cleaned_Sessions.csv'

# Local test fallback: only used if the Windows project directory does not exist.
if not GRID.exists() and not ROOT.exists():
    CLEAN = Path('/mnt/data')
    GRID = CLEAN / 'CAISO_2025_Validated_5min(1).csv'
    PRICE = CLEAN / 'CAISO_FMM_2025_Validated_Prices(1).csv'
    EV = CLEAN / 'ACN_Caltech_2020_Cleaned_Sessions(2).csv'

OUT = CLEAN
OUT.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(GRID)
raw['local_naive'] = pd.to_datetime(raw['datetime_local'], errors='coerce')
if raw['local_naive'].isna().any() or raw['local_naive'].duplicated().any():
    raise ValueError('Invalid or duplicated grid local timestamps')

# The source has artificial spring DST 02:00 slots and lacks the repeated fall hour.
# Do not guess which occurrence of the ambiguous fall hour was measured.
raw['utc'] = raw['local_naive'].dt.tz_localize('America/Los_Angeles',
                    ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')

numeric = [c for c in raw.columns if c.endswith('_MW')]
raw[numeric] = raw[numeric].apply(pd.to_numeric, errors='coerce')
valid = raw.dropna(subset=['utc']).copy()
valid['interval_start_utc'] = valid['utc'].dt.floor('15min')
agg = valid.groupby('interval_start_utc', as_index=False)[numeric].mean()
counts = valid.groupby('interval_start_utc').size().rename('grid_5min_count').reset_index()
agg = agg.merge(counts, on='interval_start_utc', validate='one_to_one')

prices = pd.read_csv(PRICE)
prices['interval_start_utc'] = pd.to_datetime(prices['interval_start_utc'], utc=True, errors='coerce')
prices['lmp_usd_per_mwh'] = pd.to_numeric(prices['lmp_usd_per_mwh'], errors='coerce')
if prices[['interval_start_utc','hub']].duplicated().any():
    raise ValueError('Duplicate price timestamp/hub records')
if prices['interval_start_utc'].isna().any():
    raise ValueError('Invalid price timestamps')
price_wide = prices.pivot(index='interval_start_utc', columns='hub', values='lmp_usd_per_mwh')
for hub in ['NP15','SP15','ZP26']:
    if hub not in price_wide.columns:
        raise ValueError('Missing price hub '+hub)
price_wide = price_wide[['NP15','SP15','ZP26']].rename(columns=lambda h:'price_'+h.lower()+'_usd_per_mwh').reset_index()

# Preserve 15-min California-local wall-clock slots; the four nonexistent and four
# ambiguous intervals are flagged, not fabricated. UTC calendar boundaries are distinct.
local_slots = pd.date_range('2025-01-01', '2025-12-31 23:45', freq='15min')
master = pd.DataFrame({'datetime_local':local_slots})
master['interval_start_utc'] = master['datetime_local'].dt.tz_localize(
    'America/Los_Angeles', ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')
master = master.merge(agg, on='interval_start_utc', how='left', validate='many_to_one')
master = master.merge(price_wide, on='interval_start_utc', how='left', validate='many_to_one')
master['dst_unresolvable'] = master['interval_start_utc'].isna()
master['grid_complete'] = master['grid_5min_count'].eq(3) & master['current_demand_MW'].notna()
master['price_complete'] = master[[f'price_{h}_usd_per_mwh' for h in ['np15','sp15','zp26']]].notna().all(axis=1)
master['model_ready_grid_price'] = master['grid_complete'] & master['price_complete'] & ~master['dst_unresolvable']
master['datetime_local'] = master['datetime_local'].astype(str)
master['interval_start_utc'] = master['interval_start_utc'].astype(str).replace('NaT','')
master.to_csv(OUT / 'PI_GNN_V2G_2025_15min_Master.csv', index=False)

sessions = pd.read_csv(EV)
for c in ['connection_utc','disconnect_utc']:
    sessions[c] = pd.to_datetime(sessions[c], utc=True, errors='coerce')
sessions['session_valid'] = (sessions['connection_utc'].notna() &
    sessions['disconnect_utc'].gt(sessions['connection_utc']) &
    pd.to_numeric(sessions['kWhDelivered'],errors='coerce').ge(0))
sessions.to_csv(OUT / 'PI_GNN_V2G_EV_Sessions_2020.csv',index=False)

summary = [
    'PI-GNN-V2G input preparation — quality summary',
    f'Grid 5-minute rows: {len(raw)}',
    f'Price hub rows: {len(prices)}',
    f'Master local wall-clock 15-minute slots: {len(master)}',
    f'Valid grid+price 15-minute slots: {int(master.model_ready_grid_price.sum())}',
    f'Unresolvable DST slots (4 spring nonexistent, 4 fall ambiguous): {int(master.dst_unresolvable.sum())}',
    f'Grid incomplete 15-minute slots: {int((~master.grid_complete).sum())}',
    f'Price incomplete 15-minute slots: {int((~master.price_complete).sum())}',
    f'EV sessions: {len(sessions)}; valid duration/energy: {int(sessions.session_valid.sum())}',
    'Demand/generation: CAISO system-wide, not feeder-node measurements.',
    'ACN sessions: 2020, not synchronized with 2025 grid and prices.',
    'No observed SOC or V2G discharge in the ACN session table.',
    'Carbon intensity not in these three files; no carbon values fabricated.',
    'Fall repeated local hour absent from grid data; do not impute silently.',
    '2025 UTC price coverage ends before final California-local evening; flag incomplete rows.',
    'Negative source values preserved.',
]
(OUT / 'PI_GNN_V2G_Integration_Report.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
print('\n'.join(summary))
print('Saved master, EV sessions, and report to',OUT)
