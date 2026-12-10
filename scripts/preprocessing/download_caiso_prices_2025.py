import os
"""Download CAISO OASIS FMM 15-minute LMP for three trading hubs, 2025.
Run: py -m pip install requests pandas
     py download_caiso_prices_2025.py
"""
import csv, io, time, zipfile
from pathlib import Path
from datetime import datetime, timedelta, timezone
import requests

ROOT = Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])) / "03_CAISO_Electricity_Prices"
ROOT.mkdir(parents=True, exist_ok=True)
DAILY = ROOT / 'FMM_2025_daily'
DAILY.mkdir(exist_ok=True)
NODES = {'TH_NP15_GEN-APND':'NP15','TH_SP15_GEN-APND':'SP15','TH_ZP26_GEN-APND':'ZP26'}
URL = 'https://oasis.caiso.com/oasisapi/SingleZip'
HEADERS = ['interval_start_utc','hub','lmp_usd_per_mwh']
session = requests.Session()
session.headers.update({'User-Agent':'Academic CAISO historical data downloader (research)'})

def fetch_day(day):
    # UTC day boundaries: no ambiguous DST offsets, no gaps between requests.
    start = datetime(day.year,day.month,day.day,tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    params = {'resultformat':6,'queryname':'PRC_RTPD_LMP','version':3,
              'market_run_id':'RTPD','node':','.join(NODES),
              'startdatetime':start.strftime('%Y%m%dT%H:%M-0000'),
              'enddatetime':end.strftime('%Y%m%dT%H:%M-0000')}
    r=session.get(URL,params=params,timeout=100)
    r.raise_for_status()
    if not zipfile.is_zipfile(io.BytesIO(r.content)):
        raise ValueError('Server did not return a ZIP archive: '+r.text[:160])
    records={}
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in z.namelist():
            if not name.lower().endswith('.csv'):
                continue
            raw=z.read(name).decode('utf-8-sig',errors='replace')
            reader=csv.DictReader(io.StringIO(raw))
            if not reader.fieldnames:
                continue
            fields={f.upper():f for f in reader.fieldnames}
            required=['INTERVALSTARTTIME_GMT','NODE','LMP_TYPE','PRC']
            if not all(f in fields for f in required):
                continue
            for row in reader:
                if row[fields['LMP_TYPE']].strip().upper()!='LMP':
                    continue
                node=row[fields['NODE']].strip()
                if node not in NODES:
                    continue
                ts=row[fields['INTERVALSTARTTIME_GMT']].strip()
                price=float(row[fields['PRC']])
                key=(ts,NODES[node])
                if key in records and records[key]!=price:
                    raise ValueError('Conflicting duplicate price: '+str(key))
                records[key]=price
    if not records:
        raise ValueError('No usable FMM LMP rows found. Check OASIS response/schema.')
    return [(ts,hub,price) for (ts,hub),price in sorted(records.items())]

def main():
    status=[]
    day=datetime(2025,1,1)
    last=datetime(2025,12,31)
    while day<=last:
        out=DAILY / ('CAISO_FMM_'+day.strftime('%Y%m%d')+'_UTC.csv')
        if out.exists() and out.stat().st_size>100:
            try:
                with out.open(newline='',encoding='utf-8') as f:
                    rows=list(csv.DictReader(f))
                if len(rows)==288 and len({(x['interval_start_utc'],x['hub']) for x in rows})==288:
                    print(day.date(),'already downloaded',flush=True)
                    status.append((day.date().isoformat(),'existing',len(rows),''))
                    day+=timedelta(days=1)
                    continue
            except Exception:
                pass
        error=''
        for attempt in range(1,4):
            try:
                rows=fetch_day(day)
                if len(rows)!=288:
                    raise ValueError(f'Expected 288 records (96 UTC intervals x 3 hubs), got {len(rows)}')
                with out.open('w',newline='',encoding='utf-8') as f:
                    writer=csv.writer(f);writer.writerow(HEADERS);writer.writerows(rows)
                print(day.date(),'downloaded',len(rows),flush=True)
                status.append((day.date().isoformat(),'ok',len(rows),''))
                error=''
                break
            except Exception as exc:
                error=str(exc)
                print(day.date(),f'attempt {attempt} failed:',error[:180],flush=True)
                time.sleep(3*attempt)
        if error:
            status.append((day.date().isoformat(),'failed',0,error))
        time.sleep(1.5)
        day+=timedelta(days=1)
    report=ROOT/'CAISO_FMM_2025_download_report.csv'
    with report.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['utc_date','status','records','error']);writer.writerows(status)
    ok=sum(x[1] in ('ok','existing') for x in status)
    print(f'Completed: {ok}/365 UTC days. Report: {report}')
    print('NOTE: This downloader groups by UTC day; compare with Pacific local trading dates only after timezone conversion.')

if __name__=='__main__':
    main()
