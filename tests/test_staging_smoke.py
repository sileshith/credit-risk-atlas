"""Small synthetic-only tests for staging. No real loan records required."""
import csv
import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

MODULE_PATH = Path(__file__).resolve().parents[1] / 'scripts/prepare_lendingclub.py'
spec = importlib.util.spec_from_file_location('prepare_lendingclub', MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestStaging(unittest.TestCase):
    def fixture(self, where: Path, *, unexpected: bool = False) -> Path:
        src = where / 'synthetic.csv.gz'
        columns = module.RAW_KEEP + ['total_pymnt', 'url']
        with gzip.open(src, 'wt', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerow(dict(id='1', issue_d='Jan-2012', earliest_cr_line='Mar-2003',
                            term=' 36 months', loan_status='Fully Paid', loan_amnt='5000', int_rate='10.5%', total_pymnt='6000'))
            w.writerow(dict(id='2', issue_d='Feb-2012', term='60 months', loan_status='Charged Off'))
            w.writerow(dict(id='3', issue_d='Mar-2018', term='36 months', loan_status='Current'))
            w.writerow(dict(id='Total amount funded in policy code 1: 1000'))
            w.writerow(dict(id='Total amount funded in policy code 2: 2000'))
            w.writerow(dict(id='Loans that do not meet the credit policy'))
            if unexpected:
                w.writerow(dict(id='unexpected', loan_status='Fully Paid'))
        return src

    def test_counts_and_private_staging(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.fixture(root)
            out = root/'out'
            module.run(src, out, module.sha256(src))
            manifest = json.loads((out/'reports/audit/staging_manifest.json').read_text())
            self.assertEqual(manifest['retained_loan_rows'], 3)
            self.assertEqual(manifest['recognized_nonloan_footer_records'], 3)
            self.assertEqual(manifest['recognized_nonloan_record_types']['section_heading'], 1)
            self.assertEqual(manifest['candidate_terminal_labels'], dict(charged_off=1, fully_paid=1, unresolved_or_other=1))
            self.assertTrue(all(manifest['checks'].values()))
            table = pq.read_table(out/'data/processed/accepted_loans_staging.parquet')
            self.assertEqual(table['resolved_chargeoff_candidate'].to_pylist(), [0, 1, None])
            self.assertEqual(table['int_rate'].to_pylist(), [10.5, None, None])
            self.assertNotIn('total_pymnt', table.column_names)
            self.assertNotIn('url', table.column_names)
            self.assertTrue(all(x == 0 for x in manifest['parse_failures'].values()))

    def test_unrecognized_nonloan_row_blocks_promotion(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.fixture(root, unexpected=True)
            out = root/'out'
            with self.assertRaises(ValueError):
                module.run(src, out, module.sha256(src))
            self.assertFalse((out/'data/processed/accepted_loans_staging.parquet').exists())


if __name__ == '__main__':
    unittest.main()
