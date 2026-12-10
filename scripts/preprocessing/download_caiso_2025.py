import os
"""Download CAISO Today's Outlook historical demand and renewable fuel-source CSVs for 2025.
Run: python -m pip install requests
     python download_caiso_2025.py
"""
from datetime import date, timedelta
from pathlib import Path
import csv
import io
import time
import requests

YEAR = 2025
ROOT = Path(os.environ.get("PIGNN_V2G_ROOT", Path(__file__).resolve().parents[2])) / "02_CAISO_Load_Renewables"
BASE = 'https://www.caiso.com/outlook/history'
REPORTS = {'demand': 'CAISO-demand', 'fuelsource': 'CAISO-renewables'}
MIN_BYTES = 100
PAUSE_SECONDS = 0.5


def valid_csv(content):
    if len(content) < MIN_BYTES or b'<html' in content[:500].lower():
        return False
    try:
        decoded = content.decode('utf-8-sig')
        rows = list(csv.reader(io.StringIO(decoded)))
        return len(rows) >= 3 and max(map(len, rows)) >= 2
    except (UnicodeError, csv.Error, ValueError):
        return False


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({'User-Agent': 'AcademicResearch-CAISO-CSV-Downloader/1.0'})
    log = []
    start, end = date(YEAR, 1, 1), date(YEAR + 1, 1, 1)
    current = start
    while current < end:
        stamp = current.strftime('%Y%m%d')
        for report, prefix in REPORTS.items():
            folder = ROOT / ('Demand_2025' if report == 'demand' else 'Renewables_2025')
            folder.mkdir(parents=True, exist_ok=True)
            destination = folder / f'{prefix}-{stamp}.csv'
            url = f'{BASE}/{stamp}/{report}.csv'
            status, reason = 'failed', ''
            if destination.exists() and valid_csv(destination.read_bytes()):
                status, reason = 'existing', 'valid CSV already present'
            else:
                for attempt in range(1, 4):
                    try:
                        response = session.get(url, timeout=35)
                        response.raise_for_status()
                        if not valid_csv(response.content):
                            raise ValueError('Response is not a valid nonempty CSV')
                        destination.write_bytes(response.content)
                        status, reason = 'downloaded', f'{len(response.content)} bytes'
                        break
                    except (requests.RequestException, ValueError) as exc:
                        reason = f'attempt {attempt}: {exc}'
                        if attempt < 3:
                            time.sleep(2 * attempt)
                    finally:
                        time.sleep(PAUSE_SECONDS)
            log.append([current.isoformat(), report, status, reason, url])
            print(f'{current} {report:<11} {status}: {reason if status == "failed" else ""}', flush=True)
        current += timedelta(days=1)
    report_file = ROOT / 'CAISO_2025_download_report.csv'
    with report_file.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'dataset', 'status', 'details', 'source_url'])
        writer.writerows(log)
    successes = sum(row[2] in ('existing', 'downloaded') for row in log)
    print(f'\nCompleted: {successes}/{len(log)} files available. Report: {report_file}')
    print('IMPORTANT: CSV structure and 5-minute completeness require a separate quality check.')


if __name__ == '__main__':
    main()
